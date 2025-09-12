#!/bin/bash
docker build -t maestro .
docker run --gpus all -it --name maestro -v $(pwd):/app maestro /bin/bash
