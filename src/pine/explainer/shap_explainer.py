"""KernelSHAP による attribution score の計算。

lime_explainer の make_explanation / make_explanation_without_separate_lr と
同じ形式の戻り値を返すので、LimeResult / LimeResultPair にそのまま渡せる。

- 特徴量: EntityPair の各セグメント（1=残す, 0=削除）
- 背景データ: 全セグメント削除（全て 0）
- 説明対象: 全セグメントあり（全て 1）
"""
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import shap

from pine.entity import EntityPair
from pine.explainer import AttributionScore
from pine.explainer.lime_explainer import generate_batch, mask_segments


def _make_model_fn(
    entity_pair: EntityPair, proba_fn: Callable, batch_size: int
) -> Callable[[np.ndarray], np.ndarray]:
    """z空間(0/1)の行列を入力に、マッチスコア(1次元)を返す関数を作る。"""

    def model_fn(zs: np.ndarray) -> np.ndarray:
        zs = np.asarray(zs)
        scores = []
        for zs_batch in generate_batch(zs, batch_size):
            masked = mask_segments(entity_pair, (zs_batch > 0.5).astype(np.int8))
            s = np.asarray(proba_fn(masked))
            scores.append(s.reshape(len(masked), -1)[:, 0])
        if not scores:
            return np.empty((0,))
        return np.concatenate(scores)

    return model_fn


def _run_kernel_shap(
    entity_pair: EntityPair,
    proba_fn: Callable,
    n_sample: Optional[int],
    random_state: Optional[int],
    batch_size: int,
    l1_reg: Union[str, float, bool] = "auto",
) -> Tuple[np.ndarray, float, float]:
    """KernelSHAP を実行する。

    Returns:
    * shap_values (np.ndarray): 各セグメントの SHAP 値 (shape=(num_features,))
    * expected_value (float): 全マスク時のスコア(=SHAPのベース値)
    * match_score (float): マスクなし時のオリジナルモデルのスコア

    l1_reg は shap.KernelExplainer.shap_values の l1_reg にそのまま渡す。
    False を指定すると Lasso による特徴選択を行わず、全特徴量で重み付き最小二乗を解く。
    "auto"(shapの既定)では、評価サンプル数/全組み合わせ数 < 0.2 のとき AIC(LassoLarsIC) で特徴選択する。
    """
    num_features = entity_pair.segment_size()
    model_fn = _make_model_fn(entity_pair, proba_fn, batch_size)
    match_score = float(model_fn(np.ones((1, num_features)))[0])
    if num_features == 0:
        return np.zeros((0,)), match_score, match_score

    # KernelExplainer は グローバルな np.random を内部で使用するため、
    # シードを設定し、終了後に元の乱数状態へ戻す（呼び出し元への副作用を防ぐ）
    rng_state = np.random.get_state()
    try:
        if random_state is not None:
            np.random.seed(random_state)
        background = np.zeros((1, num_features))
        explainer = shap.KernelExplainer(model_fn, background)
        nsamples = "auto" if n_sample is None else n_sample
        shap_values = explainer.shap_values(
            np.ones((1, num_features)), nsamples=nsamples, l1_reg=l1_reg, silent=True
        )
    finally:
        np.random.set_state(rng_state)
    shap_values = np.asarray(shap_values).reshape(-1)[:num_features]
    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    return shap_values, expected_value, match_score


def make_explanation(
    entity_pair: EntityPair,
    proba_fn: Callable,
    kernel: Callable = None,
    n_sample: int = None,
    random_state: int = 0,
    fit_intercept: bool = True,
    batch_size: int = 512,
    l1_reg: Union[str, float, bool] = "auto",
) -> Tuple[
    List[AttributionScore], List[AttributionScore], float, float, Optional[float], float
]:
    """SHAPの結果を作成する（左右に分けて返す）。

    lime_explainer.make_explanation と同じ戻り値形式。
    kernel, fit_intercept は LIME とのインターフェース互換のための引数で、使用しない。
    l1_reg: KernelSHAP の特徴選択設定（_run_kernel_shap 参照）。False で特徴選択なし。

    Returns:
    * attribution_scores_l(List) : 左商品の単語idx, スコアのペアのリスト,
    * attribution_scores_r(List) : 右商品の単語idx, スコアのペアのリスト,
    * right : マスクしない時のオリジナルモデルのスコア,
    * intercept: SHAPのベース値（全マスク時のスコア）,
    * prediction_score: None（SHAPでは該当なし）,
    * local_pred : ベース値 + SHAP値の和,
    """
    shap_values, expected_value, match_score = _run_kernel_shap(
        entity_pair, proba_fn, n_sample, random_state, batch_size, l1_reg=l1_reg
    )
    size_l = entity_pair.entity_l.segment_size()
    feature_scores_l = [
        AttributionScore(idx, float(v)) for idx, v in enumerate(shap_values[:size_l])
    ]
    feature_scores_r = [
        AttributionScore(idx, float(v)) for idx, v in enumerate(shap_values[size_l:])
    ]
    local_pred = expected_value + float(np.sum(shap_values))
    return (
        feature_scores_l,
        feature_scores_r,
        match_score,
        expected_value,
        None,
        local_pred,
    )


def make_explanation_without_separate_lr(
    entity_pair: EntityPair,
    proba_fn: Callable,
    kernel: Callable = None,
    n_sample: int = None,
    random_state: int = 0,
    fit_intercept: bool = True,
    batch_size: int = 512,
    l1_reg: Union[str, float, bool] = "auto",
) -> Tuple[List[AttributionScore], float, float, Optional[float], float]:
    """SHAPの結果を作成する（左右に分けない）。

    lime_explainer.make_explanation_without_separate_lr と同じ戻り値形式。
    """
    shap_values, expected_value, match_score = _run_kernel_shap(
        entity_pair, proba_fn, n_sample, random_state, batch_size, l1_reg=l1_reg
    )
    attribution_scores = [
        AttributionScore(idx, float(v)) for idx, v in enumerate(shap_values)
    ]
    local_pred = expected_value + float(np.sum(shap_values))
    return (
        attribution_scores,
        match_score,
        expected_value,
        None,
        local_pred,
    )
