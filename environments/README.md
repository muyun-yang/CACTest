# Environment boundaries

`requirements-eval.txt` pins the CPU audit stack. `requirements-modal.txt` pins
the local Modal client. `requirements-sc-runtime-recorded.txt` is the recorded
full final SC GPU runtime, not a BF/Adaptive/controller environment.
Do not install all of these into one environment or infer missing owners' pins.
The SC Modal image also pins its runtime packages and immutable model revision.
