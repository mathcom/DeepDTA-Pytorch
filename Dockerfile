# 1. 최신 PyTorch 및 CUDA 환경 베이스 이미지
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# 2. 작업 디렉토리 설정
WORKDIR /app

# 3. 시스템 라이브러리 설치 (RDKit 및 시각화 도구용)
RUN apt-get update && apt-get install -y \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 4. 필수 Python 패키지 설치
# environment.yml의 핵심 패키지들을 PyTorch 버전으로 이식
RUN pip install --no-cache-dir \
    pandas \
    scikit-learn \
    matplotlib \
    seaborn \
    tqdm \
    tensorboard \
    pytdc \
    jupyterlab \
    ipywidgets
    
# 5. JupyterLab 포트 노출
EXPOSE 8888

# 6. 소스 코드는 빌드 시점에 복사하지 않고, 
# 실행 시점에 'Bind Mount'로 연결할 것이므로 여기서는 비워둡니다.