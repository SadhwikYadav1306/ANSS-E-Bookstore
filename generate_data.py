"""
Quantum Event Dataset Generator
Generates synthetic quantum datasets for multiple domains
"""

import numpy as np
import pandas as pd
import os
from config import QUANTUM_DOMAINS, DATA_CONFIG, PATHS


class QuantumDataGenerator:
    """Generate synthetic quantum event datasets"""

    def __init__(self, records_per_domain=250, noise_level=0.05):
        self.records_per_domain = records_per_domain
        self.noise_level = noise_level
        self.random_state = DATA_CONFIG['random_state']
        np.random.seed(self.random_state)

    def generate_domain_data(self, domain_name, domain_config):
        """Generate data for a specific quantum domain"""
        features = domain_config['features']
        target = domain_config['target']
        n_records = self.records_per_domain

        # Initialize data dictionary
        data = {}

        # Generate feature values based on quantum physics principles
        for feature in features:
            data[feature] = self._generate_feature_values(feature, n_records)

        # Generate target based on feature interactions
        data[target] = self._generate_target(data, domain_name)

        # Add domain identifier
        data['domain'] = [domain_name] * n_records

        return pd.DataFrame(data)

    def _generate_feature_values(self, feature_name, n_records):
        """Generate realistic quantum parameter values"""

        # Energy-related parameters (eV scale)
        if 'energy' in feature_name.lower():
            return np.random.uniform(0.1, 5.0, n_records)

        # Temperature (Kelvin, including cryogenic)
        elif 'temperature' in feature_name.lower():
            return np.random.uniform(0.01, 300, n_records)

        # Voltage (Volts)
        elif 'voltage' in feature_name.lower():
            return np.random.uniform(0.1, 10.0, n_records)

        # Time-related (nanoseconds to microseconds)
        elif 'time' in feature_name.lower() or 'rate' in feature_name.lower():
            return np.random.exponential(100, n_records)

        # Probability and wave-related (0-1 scale)
        elif 'probability' in feature_name.lower() or 'wave' in feature_name.lower():
            return np.random.beta(2, 2, n_records)

        # Spin states (discrete: -0.5, 0.5)
        elif 'spin' in feature_name.lower():
            return np.random.choice([-0.5, 0.5], n_records)

        # Fidelity and efficiency (0-1 scale)
        elif 'fidelity' in feature_name.lower() or 'efficiency' in feature_name.lower():
            return np.random.beta(5, 2, n_records)

        # Noise and error rates (0-1 scale, lower values)
        elif 'noise' in feature_name.lower() or 'error' in feature_name.lower():
            return np.random.beta(2, 8, n_records)

        # Entropy measures
        elif 'entropy' in feature_name.lower():
            return np.random.uniform(0, 10, n_records)

        # Coherence and correlation (0-1 scale)
        elif 'coherence' in feature_name.lower() or 'correlation' in feature_name.lower():
            return np.random.beta(3, 3, n_records)

        # Entanglement measures (0-1 scale)
        elif 'entanglement' in feature_name.lower():
            return np.random.beta(4, 4, n_records)

        # Frequency (GHz range for qubits)
        elif 'frequency' in feature_name.lower():
            return np.random.uniform(1, 10, n_records)

        # Pressure (atmospheres)
        elif 'pressure' in feature_name.lower():
            return np.random.uniform(0.1, 100, n_records)

        # Mass (atomic mass units)
        elif 'mass' in feature_name.lower():
            return np.random.uniform(1, 500, n_records)

        # Field strength (Tesla)
        elif 'field' in feature_name.lower():
            return np.random.uniform(0.1, 10, n_records)

        # Generic quantum parameter
        else:
            return np.random.uniform(0, 1, n_records)

    def _generate_target(self, data, domain_name):
        """Generate target values based on feature interactions"""
        n_records = self.records_per_domain

        # Convert data dict to array for computation
        feature_arrays = []
        for key, values in data.items():
            if key != 'domain':
                # Normalize features to 0-1 range for target calculation
                normalized = (values - np.min(values)) / (np.max(values) - np.min(values) + 1e-10)
                feature_arrays.append(normalized)

        feature_matrix = np.column_stack(feature_arrays)

        # Domain-specific target generation logic
        if domain_name == "Semiconductors":
            # Tunneling success depends on energy, voltage, and decoherence
            weights = np.array([0.3, -0.2, 0.4, 0.3, 0.1, -0.2, 0.2, 0.15])

        elif domain_name == "Medicine":
            # Binding success depends on energy, coherence, and entanglement
            weights = np.array([0.4, -0.15, 0.1, 0.2, -0.2, 0.25, 0.3, 0.2])

        elif domain_name == "Cybersecurity":
            # Encryption strength depends on entropy, fidelity, and low error rates
            weights = np.array([0.4, -0.15, -0.3, -0.35, -0.2, 0.4, -0.3, 0.35])

        elif domain_name == "Finance":
            # Prediction confidence depends on low noise and high coherence
            weights = np.array([0.1, -0.3, 0.15, 0.25, -0.25, 0.3, 0.35, -0.2])

        elif domain_name == "Material_Science":
            # Material stability depends on lattice energy and low fluctuations
            weights = np.array([0.3, -0.1, 0.1, 0.15, 0.25, 0.2, -0.25, 0.2])

        elif domain_name == "Renewable_Energy":
            # Energy efficiency depends on photon energy and charge separation
            weights = np.array([0.4, -0.1, 0.35, 0.25, 0.2, 0.3, -0.25, 0.2])

        elif domain_name == "Healthcare":
            # Imaging quality depends on signal strength and coherence
            weights = np.array([0.25, -0.15, 0.3, 0.25, 0.3, 0.25, 0.35, 0.2])

        elif domain_name == "Space":
            # Communication fidelity depends on low noise and high entanglement
            weights = np.array([0.15, -0.2, 0.1, -0.25, 0.35, -0.3, 0.1, -0.3])

        elif domain_name == "Climate":
            # Reaction rate depends on temperature, tunneling, and activation energy
            weights = np.array([0.25, 0.3, 0.15, 0.35, 0.2, -0.2, 0.3, 0.15])

        else:  # Quantum_Computing
            # Computation success depends on fidelity and low error rates
            weights = np.array([0.35, -0.25, 0.2, 0.3, 0.3, 0.35, -0.35, -0.4])

        # Ensure weights match feature count
        weights = weights[:feature_matrix.shape[1]]
        if len(weights) < feature_matrix.shape[1]:
            weights = np.pad(weights, (0, feature_matrix.shape[1] - len(weights)), constant_values=0.1)

        # Calculate base target
        target = np.dot(feature_matrix, weights)

        # Apply sigmoid to get probability-like values (0-1)
        target = 1 / (1 + np.exp(-target))

        # Add quantum noise
        noise = np.random.normal(0, self.noise_level, n_records)
        target = np.clip(target + noise, 0, 1)

        # Convert to binary classification for some domains (>0.5 = success)
        # Keep as continuous for regression tasks
        return target

    def generate_all_domains(self):
        """Generate datasets for all quantum domains"""
        all_data = []

        print("Generating quantum event datasets...")
        for domain_name, domain_config in QUANTUM_DOMAINS.items():
            print(f"  Generating {domain_name} data...")
            domain_data = self.generate_domain_data(domain_name, domain_config)
            all_data.append(domain_data)

        # Combine all domains
        combined_data = pd.concat(all_data, ignore_index=True)

        return combined_data, all_data

    def save_datasets(self, combined_data, individual_data):
        """Save datasets to CSV files"""
        # Create data directory
        os.makedirs(PATHS['data_dir'], exist_ok=True)

        # Save combined dataset
        combined_path = os.path.join(PATHS['data_dir'], 'quantum_combined.csv')
        combined_data.to_csv(combined_path, index=False)
        print(f"\nSaved combined dataset: {combined_path} ({len(combined_data)} records)")

        # Save individual domain datasets
        for i, (domain_name, _) in enumerate(QUANTUM_DOMAINS.items()):
            domain_path = os.path.join(PATHS['data_dir'], f'quantum_{domain_name.lower()}.csv')
            individual_data[i].to_csv(domain_path, index=False)
            print(f"Saved {domain_name} dataset: {domain_path} ({len(individual_data[i])} records)")

        return combined_path


def main():
    """Main execution function"""
    print("=" * 80)
    print("QUANTUM EVENT DATASET GENERATOR")
    print("=" * 80)

    # Initialize generator
    generator = QuantumDataGenerator(
        records_per_domain=DATA_CONFIG['records_per_domain'],
        noise_level=DATA_CONFIG['noise_level']
    )

    # Generate all datasets
    combined_data, individual_data = generator.generate_all_domains()

    # Save datasets
    combined_path = generator.save_datasets(combined_data, individual_data)

    # Display statistics
    print("\n" + "=" * 80)
    print("DATASET STATISTICS")
    print("=" * 80)
    print(f"Total records: {len(combined_data)}")
    print(f"Number of domains: {len(QUANTUM_DOMAINS)}")
    print(f"Features per domain: {len(QUANTUM_DOMAINS['Semiconductors']['features'])}-{len(QUANTUM_DOMAINS['Quantum_Computing']['features'])}")

    print("\nSample data from combined dataset:")
    print(combined_data.head(10))

    print("\n" + "=" * 80)
    print("Dataset generation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
