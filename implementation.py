import torch
import torch.nn as nn
import numpy as np

class DVDQuant:
    def __init__(self, model, bit_width_weights=4, bit_width_activations=4):
        self.model = model
        self.bit_width_weights = bit_width_weights
        self.bit_width_activations = bit_width_activations

    def quantize_weights(self, weight):
        scale = (weight.max() - weight.min()) / (2 ** self.bit_width_weights - 1)
        zero_point = torch.round(-weight.min() / scale)
        quantized_weight = torch.round(weight / scale + zero_point)
        dequantized_weight = scale * (quantized_weight - zero_point)
        return dequantized_weight

    def quantize_activations(self, activation):
        scale = (activation.max() - activation.min()) / (2 ** self.bit_width_activations - 1)
        zero_point = torch.round(-activation.min() / scale)
        quantized_activation = torch.round(activation / scale + zero_point)
        dequantized_activation = scale * (quantized_activation - zero_point)
        return dequantized_activation

    def bounded_init_grid_refinement(self, weight):
        # Bounded-init Grid Refinement (BGR) for reducing quantization error
        refined_weight = weight.clamp(-1, 1)  # Example: Clamping weights to [-1, 1]
        return refined_weight

    def auto_scaling_rotated_quantization(self, activation):
        # Auto-scaling Rotated Quantization (ARQ) for activations
        rotated_activation = activation * torch.cos(torch.tensor(np.pi / 4))  # Example: Rotate by 45 degrees
        scaled_activation = rotated_activation / rotated_activation.abs().max()
        return scaled_activation

    def delta_guided_bit_switching(self, weight, delta=0.1):
        # δ-Guided Bit Switching (δ-GBS) for adaptive bit-width allocation
        variance = weight.var()
        if variance > delta:
            bit_width = 8  # Use higher bit-width for high variance
        else:
            bit_width = self.bit_width_weights  # Use default bit-width
        scale = (weight.max() - weight.min()) / (2 ** bit_width - 1)
        zero_point = torch.round(-weight.min() / scale)
        quantized_weight = torch.round(weight / scale + zero_point)
        dequantized_weight = scale * (quantized_weight - zero_point)
        return dequantized_weight

    def apply_quantization(self):
        for name, param in self.model.named_parameters():
            if 'weight' in name:
                param.data = self.bounded_init_grid_refinement(param.data)
                param.data = self.delta_guided_bit_switching(param.data)
            elif 'bias' in name:
                param.data = self.quantize_weights(param.data)

    def forward(self, x):
        x = self.auto_scaling_rotated_quantization(x)
        x = self.model(x)
        x = self.quantize_activations(x)
        return x


class SimpleVideoDiT(nn.Module):
    def __init__(self):
        super(SimpleVideoDiT, self).__init__()
        self.conv1 = nn.Conv3d(3, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(32 * 8 * 8 * 8, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


if __name__ == '__main__':
    # Dummy video data (batch_size=2, channels=3, depth=8, height=8, width=8)
    dummy_video = torch.randn(2, 3, 8, 8, 8)

    # Initialize a simple Video DiT model
    model = SimpleVideoDiT()

    # Apply DVD-Quant
    quantizer = DVDQuant(model)
    quantizer.apply_quantization()

    # Forward pass with quantized model
    output = quantizer.forward(dummy_video)
    print("Quantized Model Output:", output)