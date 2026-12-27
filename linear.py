"""Render a saved CSV pair on a linear y axis, using the CMSSW PyROOT environment."""
import argparse
from pathlib import Path
import numpy as np
import ROOT as R
from plots import graph, style_axis

def draw(folder, name, output):
    bins = np.genfromtxt(folder/(name+'.bins.csv'), names=True, delimiter=',')
    curves = np.genfromtxt(folder/(name+'.curves.csv'), names=True, delimiter=',')
    low, high = float(bins['low'][0]), float(bins['high'][-1])
    width = (high-low)/len(bins)
    mass = name.startswith('JpsiMass')
    data = graph(bins['x'],bins['data'],width/2,bins['err_low'],bins['err_high'])
    canvas = R.TCanvas('linear','',800,700)
    main = R.TPad('main','',0,.25,1,1)
    pull = R.TPad('pull','',0,0,1,.25)
    for pad in (main,pull):
        pad.SetLeftMargin(.12)
        pad.SetRightMargin(.05)
        pad.Draw()
    main.SetBottomMargin(.01)
    main.SetTopMargin(.05)
    pull.SetTopMargin(.01)
    pull.SetBottomMargin(.35)
    main.cd()
    ymax = max(max(bins['data']+bins['err_high']),max(curves['total']))
    frame = main.DrawFrame(low,0,high,1.28*ymax)
    style_axis(frame,mass,False,width)
    data.Draw('P SAME')
    legend = R.TLegend(.68,.59,.93,.90)
    legend.SetFillStyle(0)
    legend.SetBorderSize(0)
    legend.AddEntry(data,'Data','lpe')
    components = [('total','Total fit',R.kBlue)]
    if mass:
        components.append(('signal','Signal',R.kRed))
    else:
        components.extend([('prompt','Prompt J/#psi',R.kRed),('nonprompt','Nonprompt J/#psi',R.kBlack)])
    components.append(('background','Background',R.kGreen+2))
    lines = []
    for col,label,color in components:
        line = R.TGraph(len(curves),curves['x'].copy(),curves[col].copy())
        line.SetLineColor(color)
        line.SetLineWidth(3)
        line.Draw('L SAME')
        legend.AddEntry(line,label,'l')
        lines.append(line)
    legend.Draw()
    pull.cd()
    scale = np.sqrt(bins['total'])
    points = graph(bins['x'],bins['pull'],width/2,bins['err_low']/scale,bins['err_high']/scale)
    span = max(4.5,float(np.ceil(max(abs(bins['pull']))))+.75)
    bottom = pull.DrawFrame(low,-span,high,span)
    style_axis(bottom,mass,True,width)
    points.Draw('P SAME')
    for extension in ('pdf','png'):
        canvas.SaveAs(str(output/(name+'_linear.'+extension)))
    canvas.Close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    output = args.output or args.folder
    output.mkdir(parents=True,exist_ok=True)
    for name in ('JpsiMass','JpsiCtau'):
        draw(args.folder,name,output)
