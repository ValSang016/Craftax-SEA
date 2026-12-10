# 새 서버/컨테이너에서 이 실험 환경 재현

이전 서버: Docker 컨테이너, Ubuntu 24.04, host NVIDIA driver 575.64, A100 40GB x4.
conda env `craftax`: Python 3.10.20, jax/jaxlib 0.6.2 (+ jax-cuda12-plugin, CUDA 12.9 pip wheels),
flax 0.10.7, optax 0.2.8, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, wandb 0.28.1.
(repo의 `requirements-sea-cuda.txt`/`environment-*.yml`은 옛 버전(jax 0.4.35)이라 쓰지 말 것.)

## 1. 컨테이너
GPU가 보이게 띄운다 (host driver는 CUDA 12.9 이상 지원: 575 이상 권장).
```bash
docker run -d --gpus all --shm-size=16g --name craftax -v /data:/data ubuntu:24.04 sleep infinity
docker exec -it craftax bash
apt-get update && apt-get install -y git tmux wget build-essential
```

## 2. Python 환경
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /root/miniconda3
/root/miniconda3/bin/conda create -y -n craftax python=3.10.20
P=/root/miniconda3/envs/craftax/bin/python
git clone https://github.com/ValSang016/Craftax-SEA.git /root/Craftax-SEA-Dynamic3
cd /root/Craftax-SEA-Dynamic3 && git checkout hyper-hrl
$P -m pip install -r setup_env/requirements-lock.txt      # 정확한 버전 고정
$P -m pip install -e . --no-deps                     # repo 코드를 패키지로 (의존성은 위에서 고정)
```
`setup_env/conda-craftax.yml`은 참고용 전체 export (`conda env create -f`로도 가능하지만 pip lock이 우선).

## 3. 확인
```bash
nvidia-smi
$P -c "import jax; print(jax.devices())"           # CudaDevice 4개가 나와야 함
$P -m craftax.hyper_hrl.train --help
wandb login                                        # W&B 키 (entity zaezae01)
```
스모크 테스트: `bash scripts/hyper_hrl_smoke.sh` (GPU 0, arm 4개 x 2.6M 스텝, 약 5분).

## 4. 데이터 (선택)
5M 상태 데이터셋은 git에 없음. VQ 재학습, 도달 가능성 측정 등에 필요하면 이전 서버에서 복사:
`rsync -a OLD:/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M /data/craftax/abstraction_probe/` (17GB)
