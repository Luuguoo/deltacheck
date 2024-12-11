#!/bin/bash

deepspeed --num_gpus=6 train.py --deepspeed_config=ds_config.json -p 3 --step 200
