import numpy as np
from docx import Document

# Table B from the paper's S1 appendix
doc = Document("pone.0226611.s001.docx")
t = doc.tables[2]
B = np.array([[float(c.text) for c in r.cells[1:]] for r in t.rows[1:]])

# Table B has the first letter on the columns
f = B.T
np.savetxt("f_matrix.csv", f, delimiter=",", fmt="%d")
print(f.sum())
