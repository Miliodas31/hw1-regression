"""Выполнение ячеек ноутбука по порядку с сохранением результатов."""
import os, io, sys, base64
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from IPython.display import display, Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
os.chdir(root)
nb=nbformat.read('HW1_Regression_solved.ipynb',as_version=4)
shell=InteractiveShell.instance()
def show_figures(*args, **kwargs):
    for no in plt.get_fignums():
        fig=plt.figure(no)
        buffer=io.BytesIO()
        fig.savefig(buffer,format='png',bbox_inches='tight',dpi=100)
        display(Image(data=buffer.getvalue()))
    plt.close('all')
plt.show=show_figures
count=0
for i,cell in enumerate(nb.cells):
    if cell.cell_type!='code': continue
    count+=1
    print(f'Executing cell {i} ({count})',flush=True)
    with capture_output() as captured:
        result=shell.run_cell(cell.source,store_history=True)
    cell.execution_count=count
    cell.outputs=[]
    if captured.stdout: cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
    if captured.stderr: cell.outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
    for out in captured.outputs:
        cell.outputs.append(nbformat.v4.new_output('display_data',data=out.data,metadata=out.metadata))
    nbformat.write(nb,'HW1_Regression_solved.ipynb')
    if not result.success:
        print(captured.stdout,captured.stderr,flush=True)
        raise RuntimeError(f'Notebook cell {i} failed: {result.error_in_exec or result.error_before_exec}')
print('ALL CELLS EXECUTED SUCCESSFULLY',flush=True)
