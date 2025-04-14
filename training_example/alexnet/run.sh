#!/bin/bash

deepspeed --num_gpus=6 trainDS.py --deepspeed_config=ds_config.json -p 6 --step 200
