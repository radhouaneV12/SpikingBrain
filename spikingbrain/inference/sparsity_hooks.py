import torch
import torch.nn as nn
from typing import Dict, List, Any
from collections import defaultdict
from spikingbrain.core.neurons import LIFNeuron, ALIFNeuron
from spikingbrain.inference.energy_model import NeuromorphicEnergyModel


def _is_w8aspike_quant_linear(module: nn.Module) -> bool:
    """Detects BICLab W8ASpike QuantLinear modules without importing W8ASpike directly."""
    return (
        isinstance(module, nn.Linear)
        and hasattr(module, "weight_quantizer")
        and hasattr(module, "k")
    )


def _is_activation_probe_target(name: str, module: nn.Module) -> bool:
    """Identifies continuous activation / gated MLP boundaries for fallback profiling."""
    if isinstance(module, (nn.SiLU, nn.GELU, nn.ReLU)):
        return True
    return name.endswith("mlp.down_proj")


class SparsityTelemetry:
    """
    Context manager and forward-hook dispatcher that profiles layer-wise
    spike density, synaptic operations (SOPs), and dynamic energy consumption in real time.

    Supports:
    - Standalone SNN layers (LIFNeuron, ALIFNeuron)
    - BICLab W8ASpike quantized spiking layers (QuantLinear)
    - Standard HuggingFace GLA/Transformer checkpoints (fallback activation sparsity probe)
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.energy_model = NeuromorphicEnergyModel()
        self.hooks = []
        self.layer_spike_records: Dict[str, List[float]] = defaultdict(list)
        self.total_elements: int = 0
        self.total_spikes: int = 0
        self.telemetry_source: str = "none"

    def _record_tensor(self, name: str, active_count: int, numel: int):
        rate = active_count / max(numel, 1)
        self.layer_spike_records[name].append(rate)
        self.total_spikes += int(active_count)
        self.total_elements += int(numel)

    def _lif_hook_fn(self, name: str):
        def hook(module, input_tensor, output):
            spikes = output[0] if isinstance(output, tuple) else output
            if isinstance(spikes, torch.Tensor):
                with torch.no_grad():
                    self._record_tensor(name, int(spikes.sum().item()), spikes.numel())
        return hook

    def _w8aspike_pre_hook_fn(self, name: str):
        def pre_hook(module, args):
            if not args or not isinstance(args[0], torch.Tensor):
                return
            x = args[0]
            with torch.no_grad():
                k = float(getattr(module, "k", 3.0))
                vth = (x.abs().mean(dim=-1, keepdim=True).float() / k).clamp(min=1e-5, max=1e4)
                spikes_int = (x.float() / vth).round()
                active = int((spikes_int != 0).sum().item())
                self._record_tensor(name, active, spikes_int.numel())
        return pre_hook

    def _activation_pre_hook_fn(self, name: str):
        def pre_hook(module, args):
            if not args or not isinstance(args[0], torch.Tensor):
                return
            x = args[0]
            with torch.no_grad():
                active = int((x != 0).sum().item())
                self._record_tensor(name, active, x.numel())
        return pre_hook

    def _activation_hook_fn(self, name: str):
        def hook(module, input_tensor, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                with torch.no_grad():
                    active = int((tensor != 0).sum().item())
                    self._record_tensor(name, active, tensor.numel())
        return hook

    def attach(self):
        self.reset()
        lif_modules = []
        quant_modules = []
        probe_modules = []

        for name, module in self.model.named_modules():
            if isinstance(module, (LIFNeuron, ALIFNeuron)):
                lif_modules.append((name, module))
            elif _is_w8aspike_quant_linear(module):
                quant_modules.append((name, module))
            elif _is_activation_probe_target(name, module):
                probe_modules.append((name, module))

        if lif_modules:
            self.telemetry_source = "lif_neurons"
            for name, module in lif_modules:
                self.hooks.append(module.register_forward_hook(self._lif_hook_fn(name)))
        elif quant_modules:
            self.telemetry_source = "w8aspike_quant_linear"
            for name, module in quant_modules:
                self.hooks.append(module.register_forward_pre_hook(self._w8aspike_pre_hook_fn(name)))
        elif probe_modules:
            self.telemetry_source = "activation_probe"
            for name, module in probe_modules:
                if name.endswith("mlp.down_proj"):
                    self.hooks.append(module.register_forward_pre_hook(self._activation_pre_hook_fn(name)))
                else:
                    self.hooks.append(module.register_forward_hook(self._activation_hook_fn(name)))
        else:
            self.telemetry_source = "none"

    def remove(self):
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()

    def reset(self):
        self.layer_spike_records.clear()
        self.total_elements = 0
        self.total_spikes = 0

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove()

    def get_summary(self) -> Dict[str, Any]:
        global_rate = (self.total_spikes / self.total_elements) if self.total_elements > 0 else 0.0
        layer_averages = {
            name: (sum(rates) / len(rates)) if rates else 0.0
            for name, rates in self.layer_spike_records.items()
        }

        # Energy projection based on total elements
        energy_stats = self.energy_model.compute_energy(
            dense_flops=max(self.total_elements, 1),
            spike_rate=global_rate,
        )

        return {
            "telemetry_source": self.telemetry_source,
            "global_spike_rate": global_rate,
            "global_sparsity_percent": (1.0 - global_rate) * 100.0,
            "total_spikes": self.total_spikes,
            "total_synaptic_elements": self.total_elements,
            "layer_spike_rates": layer_averages,
            "energy_metrics": energy_stats,
        }
