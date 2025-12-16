import io
import os
import numpy as np
from sklearn.neighbors import KDTree
from PIL import Image
import urllib.request
from fastapi import FastAPI, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response, FileResponse

# project was heavily motivated by MAS4115 at UF and plenty of code is pasted/derived from it
# credit to Professor Park!

app = FastAPI()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
tiles: np.ndarray | None = None
tree: KDTree | None = None
tile_h: int | None = None
tile_w: int | None = None

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", include_in_schema=False)
def root():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.on_event("startup")
def load_globals():
    global tiles, tree, tile_h, tile_w

    tiles = np.load("cifar_tiles_uint8.npy", mmap_mode='r')
    tiles = tiles.astype(np.uint8, copy=False)

    means = tiles.mean(axis=(1, 2), dtype=np.float32) # (50000, 3)

    tree = KDTree(means)
    tile_h, tile_w = tiles.shape[1:3]

    print("Loaded tiles: ", tiles.shape)
    print("Tile size: ", tile_h, tile_w)


def make_mosaic(image_bytes: bytes, grid_size=(256, 256)) -> Image.Image:
    if tiles is None or tree is None or tile_h is None or tile_w is None:
        raise RunTimeError("Tiles/KDTree not initialized!")

    # load the image and condense to grid_size
    with Image.open(io.BytesIO(image_bytes)) as im:
        im = im.convert("RGB")
        im = im.resize(grid_size, Image.Resampling.BILINEAR)
        img_arr = np.asarray(im, dtype=np.uint8)  # (H, W, 3)
    H, W, _ = img_arr.shape

    # pass img pixels to KD tree; identify best mean img for each
    pixels = img_arr.reshape(-1, 3).astype(np.float32) # (H * W, 3)
    _, inds = tree.query(pixels, k=1) # (H * W, 1)
    inds = inds.reshape(H * W)  # (H * W)

    # use mean img inds to fetch the actual grid of pictures
    output = np.empty((H * tile_h, W * tile_w, 3), dtype=np.uint8)

    for i, idx in enumerate(inds.reshape(-1)):
        row = i // W
        col = i % W
        tile = tiles[idx]
        output[row*tile_h:(row+1)*tile_h, col*tile_w:(col+1)*tile_w] = tile

    return Image.fromarray(output)


@app.post("/generate")
async def mosaic_endpoint(file: UploadFile):
    data = await file.read()
    mosaic_img = make_mosaic(data, grid_size=(128, 128))

    buf = io.BytesIO()
    mosaic_img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return Response(content=buf.read(), media_type="image/jpeg")


def main():
    print('main.')


if __name__ == "__main__":
    main()
