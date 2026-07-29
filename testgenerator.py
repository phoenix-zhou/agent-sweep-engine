import sys
sys.path.append('../..')
sys.path.append('.')
sys.path.append('./')
from Tools.ReportGenerationTool import generator

b = generator("根据我的扫地机器人的使用情况，生成一份使用报告,要2026年6月份的")
print(b)