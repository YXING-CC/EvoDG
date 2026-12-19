import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.io import savemat

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("audit_data",ROOT/"scripts/audit_data.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

class AuditTest(unittest.TestCase):
    def test_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"synthetic.mat"
            outer=np.empty((5,1),dtype=object)
            for fold in range(5):
                cells=np.empty((1,26),dtype=object)
                for i in range(26):
                    cells[0,i]=np.zeros((1,1))
                for offset in (0,6):
                    for start,n in ((offset,20),(offset+3,10)):
                        seq=np.empty((n,1),dtype=object)
                        for j in range(n):
                            seq[j,0]=np.full((100,19),j+fold*1000+start*100,dtype=np.float32)
                        idx=np.tile(np.arange(1,11),n//10)
                        cells[0,start]=seq
                        cells[0,start+1]=idx[:,None]
                        cells[0,start+2]=(idx>=6).astype(int)[:,None]
                outer[fold,0]=cells
            savemat(path,{"Data_cell":outer})
            result=list(audit.rows_for(path,[1,2]))
            self.assertEqual(len(result),10)
            for r in result:
                self.assertEqual(r["train_pre"],10)
                self.assertEqual(r["test_post"],5)
                self.assertEqual(r["test_index_label_mismatch"],0)
                self.assertEqual(r["majority_test_acc"],.5)

if __name__=="__main__":unittest.main()
