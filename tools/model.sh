set -eu
mkdir -p model
cd model
weights=qwen2.5-1.5b-instruct-q4_k_m.gguf

if [ ! -x llama-b13435/llama-server ]; then
    curl -fL --retry 3 https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-macos-arm64.tar.gz -o llama.tar.gz
    echo "b8fc9481304339d3cc5f65765c15a586ac23685a889e7f1c0d72a2e3218240b4  llama.tar.gz" | shasum -a 256 -c -
    tar -xzf llama.tar.gz
fi
if [ ! -f "$weights" ]; then
    curl -fL --retry 3 "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/$weights" -o model.part
    echo "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  model.part" | shasum -a 256 -c -
    mv model.part "$weights"
fi
exec ./llama-b13435/llama-server -m "$weights" --alias qwen2.5-1.5b-instruct \
    --host 127.0.0.1 --port 18765 --parallel 8 --ctx-size 32768 \
    --gpu-layers 99 --no-webui --no-slots --cache-ram 512
