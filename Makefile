IMAGE_NAME := gcr.io/binocular-cv/rectification:latest
DOCKERFILE := Dockerfile
KUBE_JOB_YAML := ../../kubernetes/rectification-job.yaml

.PHONY: all build push apply delete

all: build push

build:
	docker build --no-cache --platform linux/amd64 -t $(IMAGE_NAME) -f $(DOCKERFILE) .

push:
	docker push $(IMAGE_NAME)

apply:
	kubectl delete job rectification --ignore-not-found
	kubectl apply -f $(KUBE_JOB_YAML)

delete:
	kubectl delete job rectification --ignore-not-found
