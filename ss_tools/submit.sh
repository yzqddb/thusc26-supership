#!/bin/bash
# Usage: submit.sh <job-name> <command...>. Submits one 2x4090 SPOT job (SuperShip).
name="$1"; shift
sco acp jobs create --workspace-name=galbot-idle-computing-power --aec2-name="${SCC_AEC2:-galbot-4090-3}" --job-name="$name" \
  --container-image-url='registry.cn-sh-01.sensecore.cn/lepton-trainingjob/nvidia24.04-ubuntu22.04-py3.10-cuda12.4-cudnn9.1-torch2.3.0-transformerengine1.5:v1.0.0-20241130-nvdia-base-image' \
  --training-framework=pytorch --worker-spec=n5lp.nn.a80.2 --worker-nodes=1 --quota-type=spot \
  --storage-mount=019908a8-2511-7900-aec9-07b367da1fa1:/mnt/home,0198a752-a7c7-7b85-883f-592d22b03062:/mnt/project,019ef47c-bd44-7a89-9bd9-94c489a3db03:/mnt/project2,019f9381-fc1e-74f7-9202-1763a409da92:/mnt/project3 \
  --command="$*"
