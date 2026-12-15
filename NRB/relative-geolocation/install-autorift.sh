#!/usr/bin/env bash

set -euo pipefail

ENV_NAME="autorift-test"
ENV_FILE="autorift-environment.yml"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Updating existing environment..."
    conda env update -f "${ENV_FILE}" --prune
else
    echo "Creating environment..."
    conda env create -f "${ENV_FILE}"
fi

conda run -n "${ENV_NAME}" python -m ipykernel install --user --name="${ENV_NAME}"

echo "Done."
echo "Activate with:"
echo "    conda activate ${ENV_NAME}"

