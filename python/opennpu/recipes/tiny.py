"""Fixed-seed architecture fragments for onboarding & CI verification across all 12nm/6nm ASIC recipes."""

import numpy as np


def export(name, directory):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(42)
    weights, nodes = [], []

    def op(kind, output, *args, **attrs):
        nodes.append(helper.make_node(kind, list(args), [output], name=output, **attrs))
        return output

    def weight(key, *dims):
        value = rng.integers(-4, 5, dims).astype(np.float32) / 32
        weights.append(numpy_helper.from_array(value, key))
        return key

    def conv(x, key, cin=32, cout=32, k=3, groups=1):
        return op("Conv", key, x, weight(key + "_w", cout, cin // groups, k, k),
                  weight(key + "_b", cout),
                  kernel_shape=[k, k], pads=[k // 2] * 4, group=groups)

    quant_mode = "bf16"

    if name in ("resnet18", "resnet50", "mobilenetv2", "mobileclip_s1", "mobileclip_s2", "zipdepth"):
        shape = [1, 32, 8, 8]
        if name == "resnet18":
            h = op("Relu", "relu1", conv("x", "conv1"))
            residual = conv(h, "conv2")
            op("Relu", "out", op("Add", "skip", residual, "x"))
            quant_mode = "int8"
        elif name in ("mobileclip_s1", "mobileclip_s2"):
            # Folded RepViT / MobileCLIP token-mixer + channel-MLP fragment
            dw = conv("x", "reparam_dw3x3", 32, 32, 3, groups=32)
            pw1 = op("Gelu", "gelu_pw", conv(dw, "pw_expand", 32, 64, 1))
            pw2 = conv(pw1, "pw_proj", 64, 32, 1)
            op("Add", "out", pw2, "x")
            quant_mode = "int8"
        elif name == "zipdepth":
            # Reparameterized encoder + W8A16 continuous depth regression head fragment
            enc = op("Relu", "enc_act", conv("x", "enc_reparam3x3", 32, 32, 3))
            dec = op("Sigmoid", "depth_sig", conv(enc, "dec_head1x1", 32, 32, 1))
            op("Add", "out", dec, "x")
        else:
            mobile = name == "mobilenetv2"
            inner = 64 if mobile else 32
            if mobile:
                for value in (0, 6):
                    weights.append(numpy_helper.from_array(np.array(value, np.float32), "limit" + str(value)))

            def activation(key, x):
                if mobile:
                    return op("Clip", key, x, "limit0", "limit6")
                return op("Relu", key, x)

            h = activation("relu1", conv("x", "conv1", 32, inner, 1))
            h = activation("relu2", conv(h, "conv2", inner, inner, groups=inner if mobile else 1))
            residual = conv(h, "conv3", inner, 32, 1)
            if mobile:
                op("Add", "out", residual, "x")
            else:
                op("Relu", "out", op("Add", "skip", residual, "x"))
                quant_mode = "int8"

    elif name in ("raft_small", "raft_large"):
        # RAFT ConvGRU gated refinement cell fragment (W8A16 Conv + SFU Sigmoid/Tanh gates + flow residual update)
        shape = [1, 32, 8, 8]
        z_gate = op("Sigmoid", "gru_z", conv("x", "conv_z", 32, 32, 3))
        r_gate = op("Sigmoid", "gru_r", conv("x", "conv_r", 32, 32, 3))
        masked_h = op("Mul", "gru_rh", r_gate, "x")
        q_cand = op("Tanh", "gru_q", conv(masked_h, "conv_q", 32, 32, 3))
        delta = op("Mul", "gru_delta", z_gate, op("Sub", "gru_diff", q_cand, "x"))
        op("Add", "out", "x", delta)

    elif name in ("dinov3_vits16", "dinov3_vitb16", "vggt_mobile", "jepa360_vits16_erp", "vggt_pano_6view"):
        # ViT / 360-JEPA / VGGT-Mobile SwiGLU + Residual Attention Projection fragment
        shape = [1, 16, 32]
        up = op("MatMul", "swiglu_up", "x", weight("up_w", 32, 64))
        gate = op("MatMul", "swiglu_gate", "x", weight("gate_w", 32, 64))
        silu = op("Mul", "silu", gate, op("Sigmoid", "sig", gate))
        swiglu = op("Mul", "swiglu", up, silu)
        proj = op("MatMul", "down_proj", swiglu, weight("down_w", 64, 32))
        if name in ("vggt_mobile", "vggt_pano_6view"):
            # DPT BF16 3D geometry refinement residual
            geo_head = op("MatMul", "dpt_bf16_head", proj, weight("geo_w", 32, 32))
            op("Add", "out", "x", geo_head)
        elif name == "jepa360_vits16_erp":
            # Spherical JEPA latent predictor head
            pred_head = op("MatMul", "jepa_pred_head", proj, weight("pred_w", 32, 32))
            op("Add", "out", "x", pred_head)
        else:
            op("Add", "out", "x", proj)

    elif name in ("gemma_1p5b_w4", "gemma4_e2b_w4", "gemma_4b_w4"):
        # Gemma GeGLU + Per-Layer Embedding (PLE) residual injection fragment (W4-g32 eligible)
        shape = [1, 16, 32]
        up = op("MatMul", "geglu_up", "x", weight("up_w", 32, 64))
        gate = op("Gelu", "geglu_gelu", op("MatMul", "geglu_gate", "x", weight("gate_w", 32, 64)))
        down = op("MatMul", "geglu_down", op("Mul", "geglu_mul", up, gate), weight("down_w", 64, 32))
        merged = op("Add", "post_ffn", "x", down)
        if name == "gemma4_e2b_w4":
            # Add asynchronously prefetched PLE residual projection
            ple_bias = weight("ple_token_embed", 1, 16, 32)
            op("Add", "out", merged, ple_bias)
        else:
            op("Identity", "out", merged)
        quant_mode = "w4g32"

    else:
        shape = [1, 16, 32]
        hidden = op("MatMul", "up", "x", weight("up_w", 32, 64))
        if name in ("qwen3_0p6b_w4", "qwen3_1p7b_w4", "smolvlm2_256m", "gated_deltanet_340m", "visage_image"):
            gate = op("MatMul", "gate", "x", weight("gate_w", 32, 64))
            act = op("Mul", "gated", hidden, op("Mul", "silu", gate, op("Sigmoid", "sigmoid", gate)))
        elif name == "mamba2_370m":
            act = op("Mul", "silu", hidden, op("Sigmoid", "sigmoid", hidden))
        else:
            act = op("Gelu", "gelu", hidden)
        op("Add", "out", "x", op("MatMul", "down", act, weight("down_w", 64, 32)))

    def tensor(key):
        return helper.make_tensor_value_info(key, TensorProto.FLOAT, shape)

    graph = helper.make_graph(nodes, "fragment_" + name, [tensor("x")], [tensor("out")], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=9)
    onnx.checker.check_model(model)
    path = directory / (name + "_fragment.onnx")
    onnx.save(model, path)
    return {"onnx": str(path), "quant": quant_mode}
