import numpy as np


class EnergyTTM:
    """Thin wrapper around Energy-TTM. Takes (N, 168) contexts, returns (N, 24) forecasts."""

    def __init__(self, revision='main', device=None, horizon=24):
        import torch
        from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction
        self.torch = torch
        self.horizon = horizon
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = TinyTimeMixerForPrediction.from_pretrained(
            'EnergyFM/energy-ttm', revision=revision, num_input_channels=1
        ).to(self.device)
        self.model.eval()

    def predict_batch(self, contexts, batch_size=256):
        torch = self.torch
        contexts = np.asarray(contexts, dtype=np.float32)
        scales = contexts.mean(axis=1, keepdims=True)
        scales[scales <= 0] = 1.0
        scaled = contexts / scales
        outs = []
        with torch.no_grad():
            for i in range(0, len(scaled), batch_size):
                x = torch.from_numpy(scaled[i:i + batch_size]).unsqueeze(-1).to(self.device)
                y = self.model(past_values=x).prediction_outputs
                outs.append(y[:, :self.horizon, 0].cpu().numpy())
        preds = np.concatenate(outs, axis=0)
        assert preds.shape[1] == self.horizon, 'unexpected forecast length: ' + str(preds.shape)
        return preds * scales