"""Convert Meta omniASR-W2V (fairseq2 .pt, loaded with weights_only=True) to a transformers Wav2Vec2Model, and verify the conversion
by the model's own SSL task: mask spans, predict the quantized target among the utterance's other frames (accuracy >> chance if right).
usage: python -I scripts/omni_convert.py <ckpt.pt> <out_dir> <test.wav/flac> [channel]"""
import sys, torch, numpy as np, soundfile as sf, torch.nn.functional as F
from scipy.signal import resample_poly
from transformers import Wav2Vec2Config, Wav2Vec2Model
ck, out, wav = sys.argv[1:4]; chn = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sd = torch.load(ck, map_location="cpu", weights_only=True)["model"]
L = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers."))
cfg = Wav2Vec2Config(hidden_size=1024, num_hidden_layers=L, num_attention_heads=16, intermediate_size=4096, feat_extract_norm="layer", conv_bias=True,
                     do_stable_layer_norm=True, num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16, hidden_act="gelu", feat_proj_dropout=0.0,
                     hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, layerdrop=0.0, mask_time_prob=0.05, apply_spec_augment=True)
m = Wav2Vec2Model(cfg).eval(); new = {}
for k, v in sd.items():
    if k.startswith("encoder_frontend.feature_extractor.layers."):
        i = k.split(".")[3]; rest = ".".join(k.split(".")[4:]); new[f"feature_extractor.conv_layers.{i}.{rest}"] = v
    elif k.startswith("encoder_frontend.post_extract_layer_norm."): new["feature_projection.layer_norm." + k.split(".")[-1]] = v
    elif k.startswith("encoder_frontend.model_dim_proj."): new["feature_projection.projection." + k.split(".")[-1]] = v
    elif k == "encoder_frontend.pos_encoder.conv.bias": new["encoder.pos_conv_embed.conv.bias"] = v
    elif k == "encoder_frontend.pos_encoder.conv.weight_g": new["encoder.pos_conv_embed.conv.parametrizations.weight.original0"] = v
    elif k == "encoder_frontend.pos_encoder.conv.weight_v": new["encoder.pos_conv_embed.conv.parametrizations.weight.original1"] = v
    elif k.startswith("encoder.layers."):
        p = k.split("."); i = p[2]; rest = ".".join(p[3:])
        rest = (rest.replace("self_attn_layer_norm", "layer_norm").replace("self_attn.output_proj", "attention.out_proj").replace("self_attn.", "attention.")
                .replace("ffn_layer_norm", "final_layer_norm").replace("ffn.inner_proj", "feed_forward.intermediate_dense").replace("ffn.output_proj", "feed_forward.output_dense"))
        new[f"encoder.layers.{i}.{rest}"] = v
    elif k.startswith("encoder.layer_norm."): new[k] = v
    elif k == "masker.temporal_mask_embed": new["masked_spec_embed"] = v
missing, unexpected = m.load_state_dict(new, strict=False); print("missing", missing, "unexpected", unexpected)
assert not missing and not unexpected

# --- verification by the SSL task
a, sr = sf.read(wav, dtype="float32"); a = a[:, chn] if a.ndim > 1 else a
a = resample_poly(a, 16000, sr).astype(np.float32) if sr != 16000 else a
c2 = np.concatenate([[0], np.cumsum(a.astype(np.float64) ** 2)]); s0 = int(np.argmax(c2[160000:] - c2[:-160000])); x = a[s0:s0 + 160000]  # loudest 10 s of this channel
ent = sd["quantizer.entries"][0]; G = 2; V = ent.shape[0] // G
def run(norm, mask_frac=0.4, seed=0):
    w = torch.tensor((x - x.mean()) / (x.std() + 1e-7) if norm else x)[None]
    with torch.no_grad():
        feat = m.feature_extractor(w).transpose(1, 2); hid, ext = m.feature_projection(feat)  # ext = layer-normed 512-d features
        T = hid.shape[1]; g = torch.Generator().manual_seed(seed); mask = torch.zeros(T, dtype=torch.bool)
        while mask.float().mean() < mask_frac: st = int(torch.randint(0, T - 10, (1,), generator=g)); mask[st:st + 10] = True
        hid = hid.clone(); hid[0, mask] = m.masked_spec_embed
        ctx = m.encoder(hid).last_hidden_state[0]
        lg = F.linear(ext[0], sd["quantizer.entry_proj.weight"], sd["quantizer.entry_proj.bias"]).view(T, G, V).argmax(-1)
        q = torch.cat([ent[gi * V + lg[:, gi]] for gi in range(G)], -1)
        y = F.linear(q, sd["final_target_proj.weight"], sd["final_target_proj.bias"]); c = F.linear(ctx, sd["final_proj.weight"], sd["final_proj.bias"])
        sim = F.normalize(c[mask], dim=-1) @ F.normalize(y, dim=-1).T  # masked frame vs every frame's target
        idx = torch.nonzero(mask)[:, 0]
        return (sim.argmax(1) == idx).float().mean().item(), int(mask.sum()), T
for norm in (True, False):
    acc, nm, T = run(norm); print(f"normalize={norm}: masked-frame target retrieval acc {acc:.3f} (chance {1 / T:.4f}, {nm} masked of {T})")
m.save_pretrained(out); print("saved", out)
