# Project Mochi

A breedable tiny-transformer artificial-life game inspired by *Creatures* (1996).

> **Status:** MVP-0 Prototype  
> Embodied controller, grounded structured perception, autonomous physiology, constrained actions, and deterministic headless simulation.

---

## Quickstart

### Prerequisites
- Python >= 3.10
- PyTorch >= 2.0
- NumPy >= 1.24
- Pydantic >= 2.0
- Pytest (for running tests)

### Installation
Editable install in local environment:
```bash
pip install -e .
```

### Running Tests
Execute the entire test suite with a single command:
```bash
pytest
```

### Running the Headless Demo
Run a deterministic simulated episode of a Mochling exploring its environment, managing hunger/energy, and selecting actions:
```bash
python3 -m mochi.demo --seed 42 --steps 20
```
Or via the console script:
```bash
mochi-demo --seed 42 --steps 20
```

---

## Architectural Principles
See [AGENTS.md](AGENTS.md) for architectural invariants and [docs/architecture.md](docs/architecture.md) for detailed technical specifications.
