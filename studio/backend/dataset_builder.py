"""Routes for building a dataset from others (Data screen > Merge datasets) and downloading any dataset as a zip.

The work is in studio.data.builder; these routes resolve sources against the registry, return the preview, build
and register the dataset, and package a dataset's folder for download.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ValidationError

from studio.data.builder import RECIPE_FILE, Recipe, build_and_register, plan, resolve_sources
from studio.data.coco import DataError

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class RecipeBody(BaseModel):
    recipe: dict[str, Any]


def _recipe(body: RecipeBody) -> Recipe:
    try:
        return Recipe.model_validate(body.recipe)
    except ValidationError as e:
        problems = [f"{'.'.join(str(x) for x in err['loc']) or 'recipe'}: {err['msg']}" for err in e.errors()]
        raise HTTPException(422, {"message": "the recipe has problems", "problems": problems}) from None


def add_dataset_builder_routes(app: FastAPI, backend) -> None:
    home = backend.home

    @app.post("/api/datasets/merge/preview")
    def merge_preview(body: RecipeBody):
        """What the merged dataset would contain, with suggested mappings for classes not mapped yet."""
        recipe = _recipe(body)
        sources, problems = resolve_sources(recipe, backend.registry, home)
        if problems:
            raise HTTPException(422, {"message": "some sources can't be used", "problems": problems})
        out = plan(recipe, sources).to_json()
        existing = backend.registry.dataset(recipe.id)
        out["rebuild"] = bool(existing and (home / "data" / recipe.id / RECIPE_FILE).is_file())
        if existing and not out["rebuild"]:
            out["problems"].append(f"a dataset with id '{recipe.id}' already exists; choose another id")
        return out

    @app.post("/api/datasets/merge", status_code=201)
    def merge_build(body: RecipeBody):
        """Build the merged dataset into data/<id> and add it to the registry (or update it, on a rebuild)."""
        recipe = _recipe(body)
        with backend._registry_lock:
            try:
                entry, updated = build_and_register(recipe, backend.registry, backend.registry_dir, home)
            except DataError as e:
                raise HTTPException(422, {"message": "the dataset can't be built", "problems": e.problems}) from None
            backend.registry = updated
        return entry

    @app.get("/api/datasets/{dataset_id}/recipe")
    def dataset_recipe(dataset_id: str):
        """How a merged dataset was built (to rebuild it, or start a new one from it)."""
        d = backend.registry.dataset(dataset_id)
        if d is None or not d.path:
            raise HTTPException(404, {"message": f"no dataset '{dataset_id}' with files here"})
        f = home / d.path / RECIPE_FILE
        if not f.is_file():
            raise HTTPException(404, {"message": f"'{dataset_id}' wasn't built by merging datasets"})
        return json.loads(f.read_text(encoding="utf-8"))

    @app.get("/api/datasets/{dataset_id}/download")
    def dataset_download(dataset_id: str):
        """The dataset's folder as a zip (COCO JSON, the layout Roboflow exports), for use anywhere else."""
        d = backend.registry.dataset(dataset_id)
        if d is None or not d.path or not (home / d.path).is_dir():
            raise HTTPException(404, {"message": f"no files for dataset '{dataset_id}' on this machine"})
        root = (home / d.path).resolve()
        target = home / ".studio" / "exports" / f"dataset-{dataset_id}.zip"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w") as z:
            for f in sorted(root.rglob("*")):
                if f.is_file() and not f.name.startswith("."):
                    # Images are already compressed: store them; compress the JSON and text files.
                    kind = zipfile.ZIP_STORED if f.suffix.lower() in IMAGE_EXT else zipfile.ZIP_DEFLATED
                    z.write(f, Path(dataset_id) / f.relative_to(root), compress_type=kind)
        tmp.replace(target)
        return FileResponse(target, filename=f"{dataset_id}.zip", media_type="application/zip")
