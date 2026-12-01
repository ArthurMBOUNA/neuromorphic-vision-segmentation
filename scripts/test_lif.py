import torch
import sinabs.layers as sl

# Création d'un neurone LIF
neuron = sl.LIF(tau_mem=0.02)

# Simulation d'une entrée pendant 10 instants
for t in range(10):

    # Entrée artificielle
    x = torch.tensor([[[[1.0]]]])

    # Passage dans le neurone
    output = neuron(x)

    print(f"Temps {t}: sortie = {output.item()}")