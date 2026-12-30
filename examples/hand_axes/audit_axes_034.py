"""Check the original parquet against both hands of the legacy 034 export."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mirrored_v1 import corrected_poses


def unit(a):
    return a / np.linalg.norm(a,axis=-1,keepdims=True)

def audit(root, path):
    import pyarrow.parquet as pq
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'dbf413f6a2fd628f5880612606fc464dd6422ce2d5e08d957d334b9dd75c8ab8':
        raise ValueError("Expected the original episode 034 source shard")
    meta=pq.read_table(root/'source-meta/episodes.parquet').slice(34,1).to_pylist()[0]
    start,end=meta['dataset_from_index'],meta['dataset_to_index']
    table=pq.read_table(path).slice(start,end-start)
    np.testing.assert_array_equal(table['episode_index'].to_numpy(),np.full(281,34))
    np.testing.assert_array_equal(table['frame_index'].to_numpy(),np.arange(281))
    if json.loads((root/'source-meta/info.json').read_text())['tcp_frame_convention'] != 'mirrored-v1':
        raise ValueError("Unexpected TCP convention")
    current=np.array(json.loads((root/'manifest.json').read_text())['tool_rotation_umi_to_rs00'])
    unitX,unitY,unitZ=np.eye(3)
    # RS00 +Z forward, +Y toward left finger, -X toward lens side.
    # UMI logs +X forward; left Y and Z are reversed in mirrored-v1.
    by_side=np.array([np.column_stack((unitZ,-unitY,unitX)),np.column_stack((-unitZ,unitY,unitX))])
    with np.load(root/'ep_034.npz') as export:
        for src,key in [('observation.state','state'),('action','action')]:
            block=np.asarray(table[src].to_pylist())
            if key=='state':
                np.testing.assert_array_equal(block[:,20:],export['umi_head_pose9'])
            arm=block[:,:20].reshape(-1,2,10)
            X=unit(arm[...,3:6])
            Z=unit(np.cross(X,arm[...,6:9]))
            Y=np.cross(Z,X)
            U=np.stack([X,Y,Z],axis=-1)
            old=export['base_T_tcp_'+key+'_m']
            np.testing.assert_allclose(arm[...,:3]+export['base_T_retarget_m'][:3,3],old[...,:3,3],atol=1e-9,rtol=0)
            R=old[...,:3,:3]
            np.testing.assert_allclose(U@current,R,atol=1.e-9,rtol=0)
            new=U@by_side
            corrected = corrected_poses(old)
            np.testing.assert_allclose(corrected[..., :3, :3], new, rtol=0, atol=1e-9)
            np.testing.assert_array_equal(corrected[..., 2:], old[..., 2:])
            print(key, len(block), "frames verified for both hands")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    audit(args.export_dir, args.parquet)
