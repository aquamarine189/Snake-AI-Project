
from roboflow import Roboflow

rf = Roboflow(api_key="vlBlSaQnjy6COxAwr2H5")
project = rf.workspace("project-fqabq").project("snake-rm-1-class")
version = project.version(4)

dataset = version.download("coco", location="dataset")
print("Dataset downloaded to:", dataset.location)