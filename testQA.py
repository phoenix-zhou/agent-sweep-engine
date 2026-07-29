import sys
sys.path.append('../..')
sys.path.append('.')
sys.path.append('./')
from Tools.RagQATool import rag_qa

print(rag_qa("为什么夏天有的地方要下冰雹?"))