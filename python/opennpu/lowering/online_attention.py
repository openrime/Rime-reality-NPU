"""Physical lowering for the separately qualified Bc128 online profile."""

from dataclasses import dataclass, replace
import math
import struct

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import broadcast_bias, dma_rows, dma_transfer, pack_attention_operand, paired_projection
from opennpu.lowering.matmul import align
from opennpu.lowering.online_fa2 import PROFILE, TILE_KEYS
from opennpu.lowering.online_fa2_prep import resident_weights
from opennpu.lowering.row_scalar import multiply_row_scalar


@dataclass(frozen=True)
class OnlineProgram:
    context: object
    pages: tuple


def lower_online(head, *, q, k, v, mask, masks, storage, destination, overlap, page_limit, max_keys,
                 batch_rows=False, retain_kv=True):
    m,n,d = head.queries,head.keys,head.width
    if not (0 < n <= max_keys and 32 <= d <= 512 and d % 32 == 0):
        raise ValueError('Online Attention target or head width is outside its qualified range')
    num_heads = len(q)
    if not len(k) or len(k)!=len(v) or num_heads%len(k):
        raise ValueError('Online Attention requires matching K/V groups')
    shares = num_heads//len(k)
    row_bytes = 2*d*num_heads
    output = storage.allocate(m,row_bytes) if destination is None else storage.require(destination,m,row_bytes)
    if any(t.address < output.address+(m-1)*output.pitch+row_bytes
           and output.address < t.address+(t.rows-1)*t.pitch+t.row_bytes for t in (*q,*k,*v)):
        raise ValueError('Online Attention output must not alias Q/K/V')
    default_scale = struct.pack('<f',1/math.sqrt(d))
    scale = default_scale if head.scale_bits is None else struct.pack('<I',head.scale_bits)
    if not 0 < struct.unpack('<I',scale)[0] < 0x7f800000:
        raise ValueError('Attention scale must be finite and positive')
    tile = TILE_KEYS
    height = 8
    offsets,cursor = {},0
    for label,size in (
            ('q',height*2*d), ('scores',height*4*tile), ('scaled',height*4*tile),
            ('mask',height*tile), ('scale',4*tile), ('e',height*2*tile),
            ('state',height*32), ('ev',height*4*d), ('o0',height*4*d), ('o1',height*4*d),
            ('rescale',height*4*d), ('context',height*2*d),
            ('operand0',tile*2*d), ('operand1',tile*2*d)):
        offsets[label] = align(cursor,64)
        cursor = offsets[label]+size
    if cursor>CAPACITY['X0'] or tile*4*d>CAPACITY['W0']:
        raise ValueError('Online Attention scratch or double-buffered KV exceeds physical capacity')
    of = offsets
    scale_ddr = storage.place(scale*tile)
    zero = storage.place(bytes(height*max(4*d,2*tile)))
    full_tiles = (n+tile-1)//tile
    resident_kv = (retain_kv and (m>2*height or shares>1)
                   and 2*d*align(n,32)<=min(CAPACITY['W0'],CAPACITY['W1']))
    pages = []

    def flush(cmds):
        for start in range(0,len(cmds),page_limit):
            page = cmds[start:start+page_limit]
            local = set()
            commands = []
            for cmd in page:
                deps = tuple(x for x in cmd.after if x in local)
                if not overlap and commands:
                    deps = (*deps,commands[-1].name)
                commands.append(replace(cmd,after=deps))
                local.add(cmd.name)
            pages.append(tuple(commands))

    for h,query in enumerate(q):
        key,value = k[h//shares],v[h//shares]
        visible = mask if masks is None else masks[h]
        for first in range(0,m,2*height):
            stripes = [(f'X{i}',row,min(height,m-row)) for i,row in
                       enumerate((first,first+height)) if row<m]
            cmds = []
            for group,row,count in stripes:
                for label,size in (('q',height*2*d),('e',height*2*tile),('o0',height*4*d)):
                    if label=='q' and count==height or label=='e' and count==height:
                        continue
                    cmds.append(dma_transfer(f'{group}.zero.{label}',group=group,sram=of[label],ddr=zero,size=size))
                cmds.extend((
                    dma_rows(f'{group}.queries',group=group,sram=of['q'],ddr=query.address+row*query.pitch,
                             rows=count,row_bytes=2*d,sram_pitch=2*d,ddr_pitch=query.pitch),
                    dma_transfer(f'{group}.scale',group=group,sram=of['scale'],ddr=scale_ddr,size=tile*4)))
            for j in range(full_tiles):
                begin=j*tile
                size=min(tile,n-begin)
                # The last tile still belongs to the Bc128 numeric profile.
                # Zero-only stripes do not change its positive eight-lane sum.
                physical_keys=align(size,32)
                at=(j if resident_kv else j%2)*tile*2*d
                stage=of[f'operand{j%2}']
                if not resident_kv or (first==0 and h%shares==0):
                    for name,src,group,wgroup in (('K',key,'X0','W0'),('V',value,'X1','W1')):
                        cmds.append(dma_rows(f'{j}.{name}.fetch',group=group,sram=stage,ddr=src.address+begin*src.pitch,
                                             rows=size,row_bytes=2*d,sram_pitch=2*d,ddr_pitch=src.pitch))
                        cmds.append(pack_attention_operand(f'{j}.{name}.pack',source_group=group,target_group=wgroup,
                                       tokens=size,padded_tokens=physical_keys,channels=d,source=stage,target=at,
                                       source_stride=2*d,transpose=name=='K'))
                previous,new = of[f'o{j%2}'],of[f'o{1-j%2}']
                exits = []
                final = j+1==full_tiles
                for group,row,count in stripes:
                    tag=f'{j}.{group}'
                    logical = b'\x01'*size if visible is None else None
                    image=b''.join((logical if logical is not None else visible[r*n+begin:r*n+begin+size])
                                   .ljust(tile,b'\0') for r in range(row,row+count))
                    cmds.append(dma_transfer(tag+'.mask',group=group,sram=of['mask'],
                                             ddr=storage.place(image),size=len(image)))
                    cmds.append(paired_projection(tag+'.qk',m=height,n=physical_keys,k=d,a_group=group,b_group='W0',
                                  c_group=group,a=of['q'],b=at,c=of['scores'],c_stride=tile*4))
                    cmds.append(broadcast_bias(tag+'.scale',group=group,rows=count,columns=physical_keys,
                                  a=of['scores'],bias=of['scale'],c=of['scaled'],
                                  a_stride=tile*4,c_stride=tile*4,bf16=False,multiply=True))
                    if physical_keys!=tile and count<height:
                        cmds.append(dma_transfer(tag+'.zero-e-tail',group=group,sram=of['e']+count*physical_keys*2,
                                                 ddr=zero,size=(height-count)*physical_keys*2))
                    for i in range(1 if batch_rows else count):
                        cmds.append(resident_weights(f'{tag}.row{i}',group=group,state=of['state']+32*i,
                             rows=count if batch_rows else 1,
                             initialize=j==0,accumulate=True,finalize=final,length=physical_keys,
                             scores=of['scaled']+i*tile*4,weights=of['e']+i*physical_keys*2,
                             score_stride=tile*4,weight_stride=physical_keys*2,
                             mask=of['mask']+i*tile,mask_stride=tile))
                    exits.append((tag,group,row,count))
                for tag,group,row,count in exits:
                    cmds.append(paired_projection(tag+'.ev',m=height,n=d,k=physical_keys,a_group=group,b_group='W1',
                                  c_group=group,a=of['e'],b=at,c=of['ev'],c_stride=d*4))
                    cmds.append(multiply_row_scalar(tag+'.alpha',group=group,rows=count,width=d,
                               source=previous,scalar=of['state'],lane=3,output=of['rescale'],scalar_stride=32))
                    cmds.append(broadcast_bias(tag+'.merge',group=group,rows=count,columns=d,
                               a=of['rescale'],bias=of['ev'],c=new,a_stride=4*d,b_stride=4*d,c_stride=4*d,bf16=False))
                    if final:
                        cmds.extend((multiply_row_scalar(tag+'.inverse',group=group,rows=count,width=d,
                               source=new,scalar=of['state']+16,lane=0,output=of['context'],scalar_stride=32,bf16=True),
                            dma_rows(tag+'.store',group=group,sram=of['context'],
                               ddr=output.address+row*output.pitch+2*h*d,rows=count,row_bytes=2*d,
                               sram_pitch=2*d,ddr_pitch=output.pitch,store=True)))
            flush(cmds)
    return OnlineProgram(output,tuple(pages))
