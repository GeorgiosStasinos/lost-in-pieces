"""Image descriptors and two tables of neighboring-piece costs."""
import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist
from PIL import Image

WEIGHTS = {
    "color": {"color": 1.0},
    "classical": {"edge": .80, "color": .10, "texture": .05, "local": .05},
    "deep": {"deep": 1.0},
    "combined": {"edge": .75, "color": .08, "texture": .04, "local": .03, "deep": .10},
}


def describe(region):
    """Return color, texture and a small Harris/gradient descriptor."""
    histogram = []
    for channel in range(3):
        counts, _ = np.histogram(region[:, :, channel], bins=16, range=(0, 256))
        histogram.extend(counts / (region.shape[0]*region.shape[1]*3))

    gray = np.asarray(region, float).mean(axis=2)/255
    responses = [ndimage.gaussian_filter(gray, 1, order=(1, 0)),
                 ndimage.gaussian_filter(gray, 1, order=(0, 1)),
                 ndimage.gaussian_laplace(gray, 1)]
    texture = []
    for response in responses:
        texture.extend([response.mean(), response.std(), np.mean(response**2)])

    dy, dx = np.gradient(gray)
    xx = ndimage.gaussian_filter(dx*dx, 1)
    yy = ndimage.gaussian_filter(dy*dy, 1)
    xy = ndimage.gaussian_filter(dx*dy, 1)
    harris = xx*yy - xy**2 - .04*(xx+yy)**2
    corners = (harris > max(.01*harris.max(), 1e-12))
    corners &= harris == ndimage.maximum_filter(harris, size=3)
    points = np.argwhere(corners)
    points = sorted(points, key=lambda p: -harris[p[0], p[1]])
    local = []
    for y, x in points:
        # An 8x8 patch must fit completely inside the region.
        if y < 4 or x < 4 or y+4 > gray.shape[0] or x+4 > gray.shape[1]:
            continue
        py, px = np.gradient(gray[y-4:y+4, x-4:x+4])
        angle = np.mod(np.arctan2(py, px), 2*np.pi)
        bins = np.floor(angle*8/(2*np.pi)).astype(int)
        vector = np.bincount(bins.ravel(), weights=np.hypot(px, py).ravel(), minlength=8)
        local.append(vector/(np.linalg.norm(vector)+1e-12))
        if len(local) == 16:
            break
    pooled = np.mean(local, axis=0) if local else np.zeros(8)
    return {"color": np.array(histogram), "texture": np.array(texture), "local": pooled}


def deep_descriptors(regions):
    """The only CNN-specific function. Uses real, frozen pretrained weights."""
    try:
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        torch.set_num_threads(2)
        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError("CNN unavailable. Install requirements-deep.txt and allow the "
                           "first download of official ResNet-18 weights.") from error
    # conv1 -> bn1 -> relu -> maxpool -> layer1; layer1 has 64 channels.
    network = torch.nn.Sequential(*list(network.children())[:5]).eval()
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]
    features = []
    with torch.inference_mode():
        for start in range(0, len(regions), 16):
            batch = []
            for region in regions[start:start+16]:
                resized = Image.fromarray(region).resize((224, 224), Image.Resampling.BILINEAR)
                batch.append(np.array(resized, dtype=np.float32).transpose(2, 0, 1)/255)
            inputs = (torch.from_numpy(np.stack(batch))-mean)/std
            output = network(inputs).mean(dim=(2, 3))  # global average pooling
            output = torch.nn.functional.normalize(output, dim=1)
            features.extend(output.numpy())
    return np.array(features)


def extract_features(states, use_deep=False):
    """Region order: full tile, top, right, bottom, left. Borders are 12px."""
    regions = []
    for state in states:
        image = state["image"]
        regions.extend([image, image[:12], image[:, -12:], image[-12:], image[:, :12]])
    descriptions = [describe(region) for region in regions]
    result = {}
    for name in ("color", "texture", "local"):
        result[name] = np.array([d[name] for d in descriptions]).reshape(len(states), 5, -1)
    if use_deep:
        result["deep"] = deep_descriptors(regions).reshape(len(states), 5, -1)
    return result


def edge_distance(states, direction):
    """Pixel agreement plus continuation of the gradient across the join."""
    images = np.array([s["image"] for s in states], dtype=float)/255
    if direction == "right":
        a, inside_a = images[:, :, -1], images[:, :, -2]
        b, inside_b = images[:, :, 0], images[:, :, 1]
    else:
        a, inside_a = images[:, -1], images[:, -2]
        b, inside_b = images[:, 0], images[:, 1]
    a, inside_a, b, inside_b = [v.reshape(len(states), -1) for v in (a, inside_a, b, inside_b)]
    pixels = cdist(a, b, "sqeuclidean")
    gradient = (cdist(2*a-inside_a, b, "sqeuclidean") +
                cdist(a, 2*b-inside_b, "sqeuclidean"))/2
    return (pixels+gradient)/(2*a.shape[1])


def make_costs(states, features, mode):
    """right[a,b]: cost of placing state b to the right of state a."""
    if mode not in WEIGHTS:
        raise ValueError("Unknown feature mode.")
    ids = np.array([s["piece"] for s in states])
    different_piece = ids[:, None] != ids[None, :]
    costs = []
    for direction, side_a, side_b in [("right", 2, 4), ("down", 3, 1)]:
        total = np.zeros((len(states), len(states)))
        for family, weight in WEIGHTS[mode].items():
            if family == "edge":
                distance = edge_distance(states, direction)
            else:
                if family not in features:
                    raise ValueError("This mode needs CNN features.")
                if family == "deep":
                    # CNN vectors are already L2-normalized. This also stays
                    # finite if a region ever produces an all-zero vector.
                    side = 1-features[family][:, side_a] @ features[family][:, side_b].T
                    tile = 1-features[family][:, 0] @ features[family][:, 0].T
                else:
                    side = cdist(features[family][:, side_a], features[family][:, side_b], "sqeuclidean")
                    tile = cdist(features[family][:, 0], features[family][:, 0], "sqeuclidean")
                distance = np.maximum(0, .9*side + .1*tile)
            # Put descriptor families on comparable scales, using no labels.
            scale = distance[different_piece].mean() + 1e-12
            total += weight*distance/scale
        total[~different_piece] = np.inf
        costs.append(total)
    return costs[0], costs[1]
