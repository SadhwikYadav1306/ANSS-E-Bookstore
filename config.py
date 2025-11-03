"""
Configuration file for AI Quantum Event Prediction System
"""

# Domain definitions with quantum parameters
QUANTUM_DOMAINS = {
    "Semiconductors": {
        "features": ["energy_level", "temperature", "voltage", "tunneling_rate", "electron_spin",
                    "decoherence_time", "wave_probability", "quantum_well_depth"],
        "target": "tunneling_success",
        "description": "Quantum tunneling in semiconductor devices"
    },
    "Medicine": {
        "features": ["binding_energy", "temperature", "molecular_mass", "spin_state",
                    "decoherence_time", "wave_probability", "quantum_coherence", "entanglement_degree"],
        "target": "binding_success",
        "description": "Quantum effects in drug-protein binding"
    },
    "Cybersecurity": {
        "features": ["key_entropy", "temperature", "quantum_noise", "bit_flip_rate",
                    "decoherence_time", "entanglement_fidelity", "measurement_error", "gate_fidelity"],
        "target": "encryption_strength",
        "description": "Quantum key distribution and encryption"
    },
    "Finance": {
        "features": ["market_volatility", "quantum_noise", "correlation_strength", "entanglement_measure",
                    "decoherence_rate", "probability_amplitude", "phase_coherence", "risk_entropy"],
        "target": "prediction_confidence",
        "description": "Quantum algorithms for financial modeling"
    },
    "Material_Science": {
        "features": ["lattice_energy", "temperature", "pressure", "phonon_frequency",
                    "electron_correlation", "spin_coupling", "quantum_fluctuation", "coherence_length"],
        "target": "material_stability",
        "description": "Quantum properties of novel materials"
    },
    "Renewable_Energy": {
        "features": ["photon_energy", "temperature", "quantum_efficiency", "exciton_binding",
                    "coherence_time", "charge_separation", "recombination_rate", "wave_coupling"],
        "target": "energy_conversion_efficiency",
        "description": "Quantum effects in solar cells and energy harvesting"
    },
    "Healthcare": {
        "features": ["spin_resonance", "temperature", "field_strength", "relaxation_time",
                    "quantum_yield", "coherence_time", "signal_intensity", "phase_encoding"],
        "target": "imaging_quality",
        "description": "Quantum sensing for medical imaging (MRI, NMR)"
    },
    "Space": {
        "features": ["radiation_energy", "temperature", "particle_flux", "quantum_vacuum_fluctuation",
                    "entanglement_distance", "decoherence_rate", "gravitational_effect", "cosmic_noise"],
        "target": "communication_fidelity",
        "description": "Quantum communication in space environments"
    },
    "Climate": {
        "features": ["molecular_vibration", "temperature", "pressure", "quantum_tunneling_rate",
                    "reaction_probability", "activation_energy", "photon_absorption", "coherence_time"],
        "target": "reaction_rate",
        "description": "Quantum effects in atmospheric chemistry"
    },
    "Quantum_Computing": {
        "features": ["gate_fidelity", "temperature", "qubit_frequency", "coupling_strength",
                    "decoherence_time", "readout_fidelity", "crosstalk_level", "error_rate"],
        "target": "computation_success",
        "description": "Quantum gate operations and error prediction"
    }
}

# Model configuration
MODEL_CONFIG = {
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 5,
        "random_state": 42
    },
    "neural_network": {
        "hidden_layers": [128, 64, 32],
        "activation": "relu",
        "epochs": 100,
        "batch_size": 32,
        "learning_rate": 0.001
    }
}

# Data generation parameters
DATA_CONFIG = {
    "records_per_domain": 250,
    "test_size": 0.2,
    "random_state": 42,
    "noise_level": 0.05
}

# Visualization settings
VIZ_CONFIG = {
    "color_scheme": "viridis",
    "figure_size": (10, 6),
    "dpi": 100
}

# File paths
PATHS = {
    "data_dir": "data",
    "models_dir": "models",
    "reports_dir": "reports",
    "visualizations_dir": "visualizations"
}
