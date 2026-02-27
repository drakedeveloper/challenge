# ML Open Project

This project contains a modular machine learning pipeline with training and monitoring, using DVC for data versioning and Docker for containerization.

## Structure
- **docker-compose.yml**: Spins up all services
- **.env**: Credentials and port configuration
- **Dockerfile.training**: Training container
- **Dockerfile.monitoring**: Monitoring container
- **dvc/.dvc/**: DVC configuration
- **data/**: Raw data (DVC tracked, not in git)
- **src/pipelines/**: Training and monitoring pipelines
- **src/steps/**: Modular pipeline steps
- **src/model/**: Model definitions

## Usage
1. Configure `.env` with your credentials and ports.
2. Add your raw data to `data/` (DVC tracked).
3. Build and run containers:
   ```sh
   docker-compose up --build
   ```
4. Modify or extend pipeline steps in `src/steps/` as needed.

## Requirements
See `requirements.txt` for dependencies.
