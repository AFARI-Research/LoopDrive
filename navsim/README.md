# NAVSIM integration

[`agents/drivoR`](agents/drivoR/) contains the DrivoR planner and shared driving components. [`agents/loopdrive`](agents/loopdrive/) implements the looped encoder, looped trajectory decoder, and inference agent. [`planning`](planning/) contains the training, cache generation, and evaluation entry points.

The official NAVSIM checkouts supply scene data types and loaders, the simulator, benchmark scorers, and visualization tools. The setup script adds the planners and their entry points to those checkouts.
