# syntax=docker/dockerfile:1
# Duckietown (daffy / ROS1 Noetic) Inference Container for Risk-Aware TD-MPC2
#
# Supported architectures:
#   - amd64   : Laptop / Desktop WiFi Offload (recommended for full Risk-Aware MPPI)
#   - arm64v8 : Duckiebot DB21M (Jetson Nano / Jetson Orin Nano / RPi4 64-bit)
#   - arm32v7 : Legacy Raspberry Pi 3/4 32-bit (use INFERENCE_MODE=policy)
#
# Build from the project root directory (duckietown-risk-tdmpc2/):
#   docker build -f deploy_ros1_daffy/Dockerfile --build-arg ARCH=amd64 -t risk-tdmpc2-daffy:amd64 .
#   docker buildx build --platform linux/arm64 -f deploy_ros1_daffy/Dockerfile --build-arg ARCH=arm64v8 -t risk-tdmpc2-daffy:arm64v8 --load .

ARG ARCH=arm64v8
ARG DISTRO=daffy
FROM duckietown/dt-ros-commons:${DISTRO}-${ARCH}

ARG ARCH
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CATKIN_WS=/code/catkin_ws \
    PYTHONPATH=/code/risk_tdmpc2:${PYTHONPATH}

# System dependencies for OpenCV & PyYAML
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-opencv \
    python3-yaml \
    python3-numpy \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch (CPU wheel by default; works cleanly on amd64 & arm64v8).
# NOTE for Jetson Nano (JetPack 4.6 / L4T R32.7) with CUDA GPU:
#   Replace the pip line below with NVIDIA's prebuilt L4T PyTorch wheel:
#   https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
#   and run the container with `--runtime nvidia`.
RUN pip3 install --no-cache-dir --upgrade pip && \
    if [ "${ARCH}" = "amd64" ]; then \
        pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; \
    else \
        pip3 install --no-cache-dir torch; \
    fi && \
    (pip3 install --no-cache-dir dt-apriltags || pip3 install --no-cache-dir pupil-apriltags || true)

# Copy model architecture, AprilTag perception module, official apriltagsDB.yaml, and default config
WORKDIR /code/risk_tdmpc2
COPY configs/default.yaml /code/risk_tdmpc2/configs/default.yaml
COPY configs/apriltagsDB.yaml /code/risk_tdmpc2/configs/apriltagsDB.yaml
COPY models/__init__.py /code/risk_tdmpc2/models/__init__.py
COPY models/risk_tdmpc2.py /code/risk_tdmpc2/models/risk_tdmpc2.py
COPY perception/__init__.py /code/risk_tdmpc2/perception/__init__.py
COPY perception/apriltag_signs.py /code/risk_tdmpc2/perception/apriltag_signs.py

# Create default weights directory (mount your best.pt at runtime via -v /path/to/best.pt:/weights/model.pt)
RUN mkdir -p /weights

# Copy ROS1 catkin package into Duckietown catkin workspace
COPY deploy_ros1_daffy/packages/risk_tdmpc2_driver ${CATKIN_WS}/src/risk_tdmpc2_driver
RUN chmod +x ${CATKIN_WS}/src/risk_tdmpc2_driver/src/risk_tdmpc2_node.py

# Build ROS1 workspace
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && \
    source ${CATKIN_WS}/devel/setup.bash 2>/dev/null || true && \
    cd ${CATKIN_WS} && catkin build risk_tdmpc2_driver --no-deps"

# Default runtime environment variables (override via `docker run -e ...`)
ENV VEHICLE_NAME=duckiebot \
    CKPT_PATH=/weights/model.pt \
    CONFIG_PATH=/code/risk_tdmpc2/configs/default.yaml \
    INFERENCE_MODE=mppi \
    DEVICE=auto \
    CMD_TOPIC="" \
    MAX_V_PHYS=0.30 \
    MAX_OMEGA_PHYS=4.5 \
    CONTROL_HZ=15.0 \
    MPPI_SAMPLES=64 \
    MPPI_ITERS=2 \
    MPPI_HORIZON=5 \
    ENABLE_STOP_RULE=true \
    FORCE_STOP_AT_RED_LINE=false \
    RED_RATIO_THRESH=0.09 \
    CROP_TOP_RATIO=0.0 \
    ENABLE_APRILTAG=true \
    ENABLE_LED_FEEDBACK=true \
    PUBLISH_DEBUG_IMAGE=true \
    APRILTAG_SIZE_M=0.065

CMD ["/bin/bash", "-c", "source /opt/ros/noetic/setup.bash && source /code/catkin_ws/devel/setup.bash && roslaunch risk_tdmpc2_driver risk_tdmpc2_driver.launch veh:=${VEHICLE_NAME} ckpt_path:=${CKPT_PATH} config_path:=${CONFIG_PATH} inference_mode:=${INFERENCE_MODE} device:=${DEVICE} cmd_topic:=${CMD_TOPIC} max_v_phys:=${MAX_V_PHYS} max_omega_phys:=${MAX_OMEGA_PHYS} control_hz:=${CONTROL_HZ} mppi_samples:=${MPPI_SAMPLES} mppi_iters:=${MPPI_ITERS} mppi_horizon:=${MPPI_HORIZON} enable_stop_rule:=${ENABLE_STOP_RULE} force_stop_at_red_line:=${FORCE_STOP_AT_RED_LINE} red_ratio_thresh:=${RED_RATIO_THRESH} crop_top_ratio:=${CROP_TOP_RATIO} enable_apriltag:=${ENABLE_APRILTAG} enable_led_feedback:=${ENABLE_LED_FEEDBACK} publish_debug_image:=${PUBLISH_DEBUG_IMAGE} apriltag_size_m:=${APRILTAG_SIZE_M}"]
