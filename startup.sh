# Configure Docker for Artifact Registry
gcloud auth configure-docker us-central1-docker.pkg.dev

# Pull and run the custom image
docker run -d \
    --gpus all \
    --name gpt-oss-server \
    -p 8000:8000 \
    --restart unless-stopped \
    us-central1-docker.pkg.dev/$(curl -s "http://metadata.google.internal/computeMetadata/v1/project/project-id" -H "Metadata-Flavor: Google")/gpt-oss-repo/gpt-oss:latest

# Wait for service to be ready
sleep 30

# Log startup completion
echo "GPT-OSS service started successfully" | logger