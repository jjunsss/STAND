"""Class index: class order, sessions and photo lists of the benchmarks."""
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

FOLDER = Path(__file__).parent / "benchmarks"


def evaluation_transform(resize, center_crop, interpolation, antialias, mean, std):
    """PIL image of any mode -> normalized tensor. The arguments are the keys of config["input"]["evaluation"].

    resize: [height, width] squeezes the whole photo to that size; a single number is the length of the shorter side.
    """
    steps = [_rgb, transforms.Resize(resize, transforms.InterpolationMode(interpolation), antialias=antialias)]
    if center_crop:
        steps.append(transforms.CenterCrop(center_crop))
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(mean, std)])


def _rgb(photo):
    return photo.convert("RGB")


def plain(name):
    """A name without case, spaces and punctuation: "ViT-B/16" and "vit_b_16" are the same."""
    return "".join(character for character in name.lower() if character.isalnum())


def list_benchmarks():
    """Names of all benchmarks."""
    return sorted(path.stem for path in FOLDER.glob("*.json"))


def load_index(benchmark, root=None, transform=None):
    """Load the class index of a benchmark. print(index) shows its sessions.

    root: folder of the official dataset download (see ClassIndex.root_hint). Without it only the lists can be read.
    transform: applied to every photo; pass model.transform to feed a model through a DataLoader. Without it the photos
        are PIL images.
    """
    files = {plain(path.stem): path for path in FOLDER.glob("*.json")}
    if plain(benchmark) not in files:
        raise ValueError(f"unknown benchmark {benchmark!r}; choose from {', '.join(list_benchmarks())}")
    lists = json.loads(files[plain(benchmark)].read_text(encoding="utf-8"))
    return ClassIndex(lists, root, transform)


class ClassIndex:
    """The classes and sessions of one benchmark. Labels are 0..n-1 in the order in which the classes arrive."""

    def __init__(self, lists, root, transform):
        self.name = lists["name"]
        self.title = lists["title"]
        self.split = lists["split"]
        self.classes = lists["classes"]
        self.base_classes = lists["base_classes"]
        self.way = lists["way"]
        self.shot = lists["shot"]
        self.num_sessions = len(lists["train"])
        self.root_hint = lists["root_hint"]
        self.download = lists["download"]
        self.notes = lists["notes"]
        self.root = None if root is None else Path(root).expanduser()
        self.transform = transform
        self._train = [[(path, label) for path, label in session] for session in lists["train"]]
        self._test = [(path, label) for path, label in lists["test"]]
        if root is not None:
            photos = [path for session in [*self._train, self._test] for path, _ in session]
            for path in {path.split("/")[0]: path for path in photos}.values():  # one photo of every top folder
                if not (self.root / path).is_file():
                    raise FileNotFoundError(f"{self.root / path} does not exist; root must be {self.root_hint}")

    def session(self, number):
        """Session 0 holds the base classes, the later sessions add `way` classes each. -1 is the last session."""
        return Session(self, range(self.num_sessions)[number])

    def __len__(self):
        return self.num_sessions

    def __iter__(self):
        return (self.session(number) for number in range(self.num_sessions))

    def __repr__(self):
        rows = [f"{self.name}: {self.title}, {self.split}", "session  classes  train   test  new classes"]
        for session in self:
            names = [self.classes[label] for label in session.classes]
            shown = ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")
            labels = f"{session.classes[0]}-{session.classes[-1]}"
            photos = f"{len(session.train_items):5}  {len(session.test_items):5}"
            rows.append(f"{session.number:7}  {labels:7}  {photos}  {shown}")
        return "\n".join(rows)


class Session:
    """Training photos of the classes that arrive, and test photos of all classes seen so far."""

    def __init__(self, index, number):
        seen = index.base_classes + number * index.way
        self.number = number
        self.classes = list(range(seen - index.way if number else 0, seen))
        self.seen_classes = list(range(seen))
        self.train_items = index._train[number]
        self.test_items = [(path, label) for path, label in index._test if label < seen]
        self.train = PhotoList(self.train_items, index.root, index.transform)
        self.test = PhotoList(self.test_items, index.root, index.transform)


class PhotoList(Dataset):
    """(image, label) for every (path, label) of a list, in the order of the list."""

    def __init__(self, items, root, transform):
        self.items = items
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def with_transform(self, transform):
        """The same photos with another transform."""
        return PhotoList(self.items, self.root, transform)

    def __getitem__(self, index):
        if self.root is None:
            raise ValueError("no photos without the dataset folder: load_index(benchmark, root=...)")
        path, label = self.items[index]
        with Image.open(self.root / path) as photo:
            image = _rgb(photo)
        return (self.transform(image) if self.transform else image), label
