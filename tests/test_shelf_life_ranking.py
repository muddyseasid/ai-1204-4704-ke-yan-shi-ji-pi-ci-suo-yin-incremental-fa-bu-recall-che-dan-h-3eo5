"""效期特征跨分代同口径与查询时刻动态衰减回归测试。

覆盖缺陷：建段时把「批次剩余效期」固化进 8 维属性向量，跨分代补量后新旧段
沿用各自建段基准，同一查询时刻新旧批次不可比；查询时点后移时临期批次得分/
排位被冻结。修复后效期维度在检索时刻按统一 query_epoch_sec 重算：

1. 跨分代补量后，同一查询时刻新旧批次改用同一效期口径，落盘旧基准不再参与排位；
2. 查询时点后移时，临期批次的向量余弦与融合排位真实下移；
3. 排位再怎么随效期变化，化学匹配更远（无精确 CAS 命中）的批次不得反超精确匹配。
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from reagent_index_ops.batch_ingestor import BatchIngestorService
from reagent_index_ops.core.index_catalog import IndexCatalog
from reagent_index_ops.inverted_delta import InvertedDeltaService
from reagent_index_ops.inverted_delta.delta_builder import (
    SHELF_DIMENSION_INDEX,
    reencode_document_vector_at_query,
)
from reagent_index_ops.search_executor import SearchExecutorService, SearchRequest
from reagent_index_ops.search_executor.hybrid_ranker import parse_query_epoch_sec
from reagent_index_ops.segment_committer import SegmentCommitterService


def _lot(
    lot_id: str,
    valid_until: str,
    *,
    valid_from: str = "2026-01-01T00:00:00Z",
    name: str = "乙腈 Acetonitrile HPLC级流动相",
    code: str = "RG-ACN-HPLC",
    cas: str = "75-05-8",
    grade: str = "HPLC",
) -> dict:
    return {
        "lot_id": lot_id,
        "reagent_code": code,
        "cas_no": cas,
        "reagent_name": name,
        "grade": grade,
        "purity_pct": 99.95,
        "storage_temp_c": 20.0,
        "hazard_level": 3,
        "pack_volume_ml": 4000.0,
        "polarity_index": 5.8,
        "supplier": "国药化学试剂",
        "supplier_tier": 3,
        "application_tags": ["液相色谱", "流动相"],
        "valid_from": valid_from,
        "valid_until": valid_until,
    }


class TestShelfLifeCrossGenerationCalibration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="reagent_shelf_")
        self.catalog = IndexCatalog(Path(self._tmp.name) / "shelf.sqlite3")
        self.ingestor = BatchIngestorService()
        self.delta_service = InvertedDeltaService()
        self.committer = SegmentCommitterService(self.catalog)
        self.searcher = SearchExecutorService(self.catalog, delta_service=self.delta_service)

    def tearDown(self) -> None:
        self.catalog.close()
        self._tmp.cleanup()

    def _commit(self, records: list[dict], lock: int, reference_timestamp: str) -> None:
        segment = self.delta_service.build_segment(
            self.ingestor.ingest_records(records).accepted,
            reference_timestamp=reference_timestamp,
        )
        self.committer.commit_delta(segment, expected_lock_version=lock)

    def _search(self, query_time: str) -> list:
        resp = self.searcher.execute_query(
            SearchRequest(
                query="乙腈 75-05-8 流动相",
                top_k=10,
                query_time=query_time,
                use_cache=False,
            )
        )
        return list(resp.hits)

    def test_snapshot_marks_query_time_relative_shelf_encoding(self) -> None:
        self._commit([_lot("LOT-A", "2027-01-01T00:00:00Z")], 0, "2026-06-15T00:00:00Z")
        snapshot = self.catalog.get_generation("GEN-0001")["snapshot"]
        self.assertEqual(snapshot["schema_version"], 2)
        self.assertEqual(snapshot["shelf_encoding"]["mode"], "query_time_relative")
        self.assertEqual(snapshot["shelf_encoding"]["shelf_dimension_index"], SHELF_DIMENSION_INDEX)

    def test_cross_generation_lots_share_single_query_epoch_calibration(self) -> None:
        """旧段（建段基准 2026-06-15）与跨代补量新段（建段基准 2026-09-01）在同一查询时刻同口径。"""
        self._commit(
            [_lot("LOT-OLD-SEG", "2027-01-01T00:00:00Z")],
            0,
            "2026-06-15T00:00:00Z",
        )
        self._commit(
            [_lot("LOT-NEW-SEG", "2027-06-01T00:00:00Z", valid_from="2026-06-01T00:00:00Z")],
            1,
            "2026-09-01T00:00:00Z",
        )

        snapshot = self.catalog.get_generation("GEN-0002")["snapshot"]
        old_doc = snapshot["documents"]["LOT-OLD-SEG"]
        new_doc = snapshot["documents"]["LOT-NEW-SEG"]

        query_epoch = parse_query_epoch_sec("2026-09-01T00:00:00Z")
        old_vec = reencode_document_vector_at_query(old_doc, query_epoch)
        new_vec = reencode_document_vector_at_query(new_doc, query_epoch)

        # 两个 8 维向量均保持单位长度，且仅效期维度随批次到期时刻不同而变化
        self.assertEqual(len(old_vec), 8)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in old_vec)), 1.0, places=4)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in new_vec)), 1.0, places=4)
        # 更新鲜（valid_until 更晚）的批次在统一口径下效期维度严格更高
        self.assertGreater(new_vec[SHELF_DIMENSION_INDEX], old_vec[SHELF_DIMENSION_INDEX])
        # 重算结果与建段基准无关：把同一文档放到另一 query epoch 才会变化，同刻重算确定性一致
        self.assertEqual(
            reencode_document_vector_at_query(old_doc, query_epoch),
            old_vec,
        )
        # 落盘的建段向量保留为审计基准，但与查询口径重算值不同（旧基准已失效）
        self.assertNotAlmostEqual(
            old_doc["attribute_vector"][SHELF_DIMENSION_INDEX],
            old_vec[SHELF_DIMENSION_INDEX],
            places=5,
        )

    def test_query_clock_advancing_pushes_near_expiry_lot_downward(self) -> None:
        """同化学同 CAS、仅效期不同的两批次：查询时点后移，临期批次余弦与排位真实下移。"""
        self._commit(
            [_lot("LOT-FRESH", "2027-06-01T00:00:00Z", valid_from="2026-06-01T00:00:00Z")],
            0,
            "2026-06-15T00:00:00Z",
        )
        self._commit(
            [_lot("LOT-NEAR-EXPIRY", "2027-01-01T00:00:00Z")],
            1,
            "2026-09-01T00:00:00Z",
        )

        early = {h.lot_id: h for h in self._search("2026-06-20T00:00:00Z")}
        mid = {h.lot_id: h for h in self._search("2026-11-01T00:00:00Z")}
        late = {h.lot_id: h for h in self._search("2026-12-20T00:00:00Z")}

        # 临期批次的向量余弦随查询时刻后移单调下降（旧实现被冻结为同一常数）
        self.assertGreater(
            early["LOT-NEAR-EXPIRY"].vector_cosine,
            mid["LOT-NEAR-EXPIRY"].vector_cosine,
        )
        self.assertGreater(
            mid["LOT-NEAR-EXPIRY"].vector_cosine,
            late["LOT-NEAR-EXPIRY"].vector_cosine,
        )
        # 更新鲜批次同样衰减，但衰减更慢；二者余弦差距随时间拉大
        gap_early = early["LOT-FRESH"].vector_cosine - early["LOT-NEAR-EXPIRY"].vector_cosine
        gap_late = late["LOT-FRESH"].vector_cosine - late["LOT-NEAR-EXPIRY"].vector_cosine
        self.assertGreater(gap_late, gap_early)

        # 临期批次的融合排位真实下移（新鲜批次在更晚时刻稳居其前）
        self.assertLess(late["LOT-FRESH"].rank, late["LOT-NEAR-EXPIRY"].rank)
        # 晚时刻临期批次的名次不早于早时刻（排位只允许下移或持平，不得逆势上升）
        self.assertGreaterEqual(
            late["LOT-NEAR-EXPIRY"].rank,
            early["LOT-NEAR-EXPIRY"].rank,
        )

    def test_distant_chemical_match_never_overtakes_exact_cas_match(self) -> None:
        """效期再新鲜、向量余弦再高，无精确 CAS 命中的远匹配批次也不得反超精确匹配。"""
        self._commit(
            [
                _lot("LOT-ACN-FRESH", "2027-06-01T00:00:00Z", valid_from="2026-06-01T00:00:00Z"),
                _lot("LOT-ACN-NEAR", "2027-01-01T00:00:00Z"),
            ],
            0,
            "2026-06-15T00:00:00Z",
        )
        # 远匹配：不同 CAS、不同试剂，仅共享「流动相」泛词，但效期给得极长
        self._commit(
            [
                _lot(
                    "LOT-MEOH-DISTANT",
                    "2029-12-31T00:00:00Z",
                    name="甲醇 Methanol 质谱级 LC-MS 流动相",
                    code="RG-MEOH-LCMS",
                    cas="67-56-1",
                    grade="LCMS",
                )
            ],
            1,
            "2026-09-01T00:00:00Z",
        )

        exact_lots = {"LOT-ACN-FRESH", "LOT-ACN-NEAR"}
        for query_time in (
            "2026-06-20T00:00:00Z",
            "2026-12-20T00:00:00Z",
            "2027-05-01T00:00:00Z",
        ):
            hits = self._search(query_time)
            ordered = [h.lot_id for h in hits]
            present_exact = [lot_id for lot_id in ordered if lot_id in exact_lots]
            self.assertTrue(present_exact, f"{query_time} 应至少保留一个精确 CAS 匹配批次")
            if "LOT-MEOH-DISTANT" in ordered:
                distant_rank = ordered.index("LOT-MEOH-DISTANT")
                for exact_lot in present_exact:
                    self.assertLess(
                        ordered.index(exact_lot),
                        distant_rank,
                        f"{query_time} 远匹配批次反超了精确匹配 {exact_lot}",
                    )

    def test_stored_build_time_vector_is_not_used_for_ranking(self) -> None:
        """端到端：同一查询在不同时刻命中不同余弦，证明排位读取的是查询口径而非落盘旧向量。"""
        self._commit([_lot("LOT-A", "2027-01-01T00:00:00Z")], 0, "2026-06-15T00:00:00Z")
        first = self._search("2026-06-20T00:00:00Z")
        second = self._search("2026-12-20T00:00:00Z")
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertNotAlmostEqual(
            first[0].vector_cosine,
            second[0].vector_cosine,
            places=5,
        )
        self.assertGreater(first[0].vector_cosine, second[0].vector_cosine)


if __name__ == "__main__":
    unittest.main()
