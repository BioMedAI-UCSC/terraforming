# Terraforming

Install the `gcm3d` extra to run the differentiable Mars circulation model.
The wheel includes the NASA Ames surface, terrain and dust inputs.

```python
from src.celestials.planets.mars import MarsGCM

model = MarsGCM()
forecast = model.run(steps=16)
print(forecast.surface_temperature[0].shape)
```

See the [repository](https://github.com/BioMedAI-UCSC/terraforming) for
the dust recovery notebook, model assumptions and neural component examples.
