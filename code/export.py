# Export a trained checkpoint to ONNX for the browser demo on my website.
# Usage (from the repo root):
#   python code/export.py checkpoints/run_005_best.pth brain_tumour_cnn.onnx
# Needs: pip install onnx onnxscript onnxruntime
# It also runs one random input through PyTorch and ONNX Runtime and prints the
# largest difference between the two outputs, which should be tiny (~1e-6).
import sys, torch, numpy as np, onnxruntime as ort
from model_architecture import NeuralNetwork
ckpt, out = sys.argv[1], sys.argv[2]
net = NeuralNetwork()
net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
net.eval()
print("params:", sum(p.numel() for p in net.parameters()))
dummy = torch.randn(1, 3, 256, 256)
torch.onnx.export(net, (dummy,), out, dynamo=True, external_data=False,
                  input_names=["image"], output_names=["logits"])
x = torch.randn(4, 3, 256, 256)
with torch.no_grad(): ref = net(x[:1]).numpy()
sess = ort.InferenceSession(out)
got = sess.run(None, {"image": x[:1].numpy()})[0]
print("max abs diff:", np.abs(ref - got).max())
