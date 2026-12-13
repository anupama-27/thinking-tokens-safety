import modal

app = modal.App("hello-gpu")

@app.function(gpu="L4", timeout=300)
def check():
    import subprocess
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)

@app.local_entrypoint()
def main():
    check.remote()