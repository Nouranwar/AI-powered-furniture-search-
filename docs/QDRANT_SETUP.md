# Qdrant Vector Database Setup Guide

This guide explains how to install Docker, configure WSL 2 on Windows, run Qdrant locally using Docker, and connect the application with the vector database.

---

# 1. Prerequisites

Before installing Qdrant locally, make sure your machine has:

- Windows 10 version 2004+ or Windows 11
- 64-bit CPU (Intel/AMD x64)
- Virtualization enabled in BIOS
- At least:
  - 4 GB RAM available
  - 5 GB free storage

---

# 2. Install Docker Desktop

Qdrant runs inside a Docker container, so Docker Desktop is required.

## Download Docker Desktop

Official download:

https://www.docker.com/products/docker-desktop/

Choose:

```
Docker Desktop for Windows (AMD64)
```

### Important

AMD64 does **not** mean only AMD processors.

It supports:

- Intel Core CPUs 
- AMD Ryzen CPUs 

Do not install ARM64 unless your device uses an ARM processor (for example Snapdragon-based laptops).

---

## Install Docker Desktop

Steps:

1. Download Docker Desktop installer.
2. Run the installer.
3. Accept the license agreement.
4. Enable:

```
Use WSL 2 instead of Hyper-V
```

(if available)

5. Finish installation.
6. Restart your computer.

---

# 3. Install WSL 2 (Windows Subsystem for Linux)

Docker Desktop uses WSL 2 as the Linux backend.

Open:

```
Command Prompt as Administrator
```

Run:

```bash
wsl --install
```

This installs:

- Windows Subsystem for Linux
- WSL 2 kernel
- Ubuntu Linux distribution

After installation:

1. Restart your computer.
2. Open Ubuntu.
3. Create a Linux username and password.

---

## Verify WSL Installation

Check WSL status:

```bash
wsl --status
```

Expected:

```
Default Version: 2
```

Check installed distributions:

```bash
wsl -l -v
```

Expected:

```
NAME      STATE     VERSION
Ubuntu    Running   2
```

---

# 4. Verify Docker Installation

Check Docker version:

```bash
docker --version
```

Example:

```
Docker version 29.x.x
```

Test Docker:

```bash
docker run hello-world
```

Expected output:

```
Hello from Docker!
This message shows that your installation appears to be working correctly.
```

---

# 5. Install and Run Qdrant

## Pull Qdrant Docker Image

We use **Qdrant v1.18.3** to keep the environment consistent across all team members.

```bash
docker pull qdrant/qdrant:v1.18.3
```

---

## Create and Start Qdrant Container

### Windows CMD:

```cmd
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

### PowerShell/Linux:

```bash
docker run -d \
--name qdrant \
-p 6333:6333 \
-p 6334:6334 \
-v qdrant_storage:/qdrant/storage \
qdrant/qdrant
```

---

## Command Explanation

| Option | Description |
|---|---|
| `-d` | Run container in background |
| `--name qdrant` | Container name |
| `6333` | REST API port |
| `6334` | gRPC API port |
| `qdrant_storage` | Persistent vector storage |

---

# 6. Verify Qdrant Is Running

Check running containers:

```bash
docker ps
```

Expected:

```
IMAGE           STATUS
qdrant/qdrant   Up
```

---

Check Qdrant logs:

```bash
docker logs qdrant
```

Live logs:

```bash
docker logs -f qdrant
```

---

# 7. Open Qdrant Dashboard

Qdrant provides a web dashboard to view collections and vectors.

Open:

```
http://localhost:6333/dashboard
```

You should see the Qdrant dashboard.

You can also test the API:

```
http://localhost:6333
```

Expected response:

```json
{
  "title": "qdrant - vector search engine"
}
```

---

# 8. Useful Docker Commands

## Start Qdrant

If the container already exists:

```bash
docker start qdrant
```

---

## Stop Qdrant

```bash
docker stop qdrant
```

---

## Restart Qdrant

```bash
docker restart qdrant
```

---

## View Logs

```bash
docker logs qdrant
```

---

## List Running Containers

```bash
docker ps
```

---

## List All Containers

```bash
docker ps -a
```

---

## Remove Qdrant Container

Remove only the container:

```bash
docker rm qdrant
```

Remove container and stored data:

```bash
docker rm -v qdrant
```

---

# 9. Connect Qdrant With Python

Install the client:

```bash
pip install qdrant-client
```

Local connection:

```python
from qdrant_client import AsyncQdrantClient


client = AsyncQdrantClient(
    host="localhost",
    port=6333
)
```

For local Qdrant:

- No API key is required.
- No URL from Qdrant Cloud is needed.

---

# 10. Environment Configuration

Example `.env`:

```env
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

Example settings:

```python
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
```

---

# 11. Troubleshooting

## Docker Desktop stuck on "Starting Engine"

Check WSL:

```bash
wsl --status
```

Restart:

- Docker Desktop
- Windows machine

---

## Container Name Already Exists

Error:

```
Conflict. The container name "qdrant" is already in use
```

Solution:

Start existing container:

```bash
docker start qdrant
```

or remove it:

```bash
docker rm qdrant
```

---

## Port Already Used

Error:

```
Bind for 0.0.0.0:6333 failed
```

Check running containers:

```bash
docker ps
```

Stop the container using the port.

---

## Qdrant Point ID Error

Error:

```
value xxx is not a valid point ID
```

Qdrant only accepts:

- Integer IDs
- UUID IDs

Invalid:

```python
id="chair_001"
```

Valid:

```python
id=1
```

or:

```python
import uuid

id=str(uuid.uuid4())
```

Custom IDs should be stored inside payload:

```python
payload={
    "product_id": "chair_001"
}
```

---

# 12. Team Setup Workflow

Every developer should:

1. Install Docker Desktop.
2. Install WSL 2.
3. Start Qdrant container.
4. Clone the repository.
5. Install project requirements.

Qdrant data is stored in:

```
qdrant_storage
```

Docker volume.

The data will remain available even after restarting the container.

---

# Official Documentation

## Docker Desktop

https://docs.docker.com/desktop/

## WSL Installation

https://learn.microsoft.com/windows/wsl/install

## Qdrant Documentation

https://qdrant.tech/documentation/

## Qdrant Docker Quick Start

https://qdrant.tech/documentation/quick-start/