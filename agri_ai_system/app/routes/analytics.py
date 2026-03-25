from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import APIRouter, HTTPException

from app.models.schemas import CropInsightsResponse
from app.services.data_loader import DataLoaderService

router = APIRouter(prefix="/analytics", tags=["Analytics"])
_loader = DataLoaderService(Path(__file__).resolve().parents[2] / "data")


def _find_col(columns: List[str], keyword_options: List[str]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    for keyword in keyword_options:
        for lc, original in lowered.items():
            if keyword in lc:
                return original
    return None


@router.get("/crop-insights", response_model=CropInsightsResponse)
def crop_insights() -> CropInsightsResponse:
    try:
        df = _loader.load_dataset_dataframe()

        columns = list(df.columns)
        soil_col = _find_col(columns, ["soil"])
        crop_col = _find_col(columns, ["crop", "plant"])
        season_col = _find_col(columns, ["season", "month"])
        irrigation_col = _find_col(columns, ["irrigation", "water"])
        yield_col = _find_col(columns, ["yield", "production", "output"])

        best_crops_by_soil: List[Dict[str, Any]] = []
        if soil_col and crop_col:
            grouped = (
                df.groupby([soil_col, crop_col]).size().reset_index(name="count")
                .sort_values([soil_col, "count"], ascending=[True, False])
            )
            best_crops_by_soil = grouped.groupby(soil_col).head(3).to_dict(orient="records")

        seasonal_patterns: List[Dict[str, Any]] = []
        if season_col and crop_col:
            season_group = (
                df.groupby([season_col, crop_col]).size().reset_index(name="count")
                .sort_values([season_col, "count"], ascending=[True, False])
            )
            seasonal_patterns = season_group.groupby(season_col).head(3).to_dict(orient="records")

        irrigation_impact: List[Dict[str, Any]] = []
        if irrigation_col:
            if yield_col and pd.api.types.is_numeric_dtype(df[yield_col]):
                irr = (
                    df.groupby(irrigation_col)[yield_col]
                    .mean()
                    .reset_index(name="avg_yield")
                    .sort_values("avg_yield", ascending=False)
                )
                irrigation_impact = irr.to_dict(orient="records")
            else:
                irr_counts = (
                    df.groupby(irrigation_col)
                    .size()
                    .reset_index(name="record_count")
                    .sort_values("record_count", ascending=False)
                )
                irrigation_impact = irr_counts.to_dict(orient="records")

        overview = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "available_columns": columns,
            "used_columns": {
                "soil": soil_col,
                "crop": crop_col,
                "season": season_col,
                "irrigation": irrigation_col,
                "yield": yield_col,
            },
        }

        return CropInsightsResponse(
            best_crops_by_soil=best_crops_by_soil,
            seasonal_patterns=seasonal_patterns,
            irrigation_impact=irrigation_impact,
            dataset_overview=overview,
        )
    except Exception as exc:  # pragma: no cover - runtime error surface
        raise HTTPException(status_code=500, detail=str(exc)) from exc
