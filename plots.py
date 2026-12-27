"""ROOT projections with logarithmic main pad, component overlays and pull pad."""
from array import array
from pathlib import Path
import numpy as np
from scipy.special import gammaincinv
import ROOT as R

R.gROOT.SetBatch(True)
R.gStyle.SetOptStat(0)
R.gStyle.SetEndErrorSize(2)
R.gErrorIgnoreLevel = R.kWarning


def errors(count):
    # Central 68.27% Poisson intervals, including empty cells.
    tail = .158655253931457
    lower = np.where(count>0, gammaincinv(np.maximum(1,count), tail), 0.)
    upper = gammaincinv(count+1, 1-tail)
    return count-lower, upper-count


def graph(x, y, half_width, lo, hi):
    points = R.TGraphAsymmErrors(len(x))
    for i in range(len(x)):
        points.SetPoint(i, float(x[i]), float(y[i]))
        points.SetPointError(i, half_width, half_width, float(lo[i]), float(hi[i]))
    points.SetMarkerStyle(20)
    points.SetMarkerSize(.82)
    points.SetLineWidth(1)
    return points


def style_axis(frame, is_mass, pull, width):
    xaxis = frame.GetXaxis()
    yaxis = frame.GetYaxis()
    if pull:
        xaxis.SetTitle('m(#mu^{+}#mu^{-}) [GeV]' if is_mass else 'c#tau(#mu^{+}#mu^{-}) [cm]')
        xaxis.SetTitleSize(.13)
        xaxis.SetLabelSize(.10)
        xaxis.SetTitleOffset(1.)
        yaxis.SetTitle('Pull')
        yaxis.SetTitleSize(.13)
        yaxis.SetLabelSize(.10)
        yaxis.SetTitleOffset(.35)
        yaxis.SetNdivisions(305)
    else:
        xaxis.SetLabelSize(0)
        xaxis.SetTickLength(0)
        yaxis.SetTitle(f'Events / ( {width:.3f} GeV )' if is_mass else f'Events / ( {width:.4f} cm )')
        yaxis.SetTitleSize(.040 if is_mass else .045)
        yaxis.SetTitleOffset(1.36 if is_mass else 1.15)
        yaxis.SetLabelSize(.045)


def projection(path, model, events, axis, limits, bins, zoom=False):
    is_mass = axis=='mass'
    low, high = limits
    edges = np.linspace(low, high, bins+1)
    width = (high-low)/bins
    centers = (edges[:-1]+edges[1:])/2
    counts = np.histogram(events, edges)[0]
    low_error, high_error = errors(counts)
    components = model.counts(axis, edges)
    expected = components.sum(axis=0)
    pulls = (counts-expected)/np.sqrt(expected)
    data = graph(centers, counts, width/2, low_error, high_error)
    pull_data = graph(centers, pulls, width/2, low_error/np.sqrt(expected), high_error/np.sqrt(expected))
    points = np.linspace(low, high, 1001)
    prompt, nonprompt, background = width * (
        model.project_mass(points) if is_mass else model.project_ct(points))
    total = prompt+nonprompt+background

    # Export before the display floor for the logarithmic canvas is applied.
    np.savetxt(path.with_suffix('.bins.csv'),
               np.column_stack((edges[:-1],edges[1:],centers,counts,low_error,high_error,
                                *components,components[0]+components[1],expected,pulls)),
               delimiter=',',fmt='%.16g',comments='',
               header='low,high,x,data,err_low,err_high,prompt,nonprompt,background,signal,total,pull')
    np.savetxt(path.with_suffix('.curves.csv'),
               np.column_stack((points,prompt,nonprompt,background,prompt+nonprompt,total)),
               delimiter=',',fmt='%.16g',comments='',header='x,prompt,nonprompt,background,signal,total')
    canvas = R.TCanvas('projection', '', 800, 700)
    main = R.TPad('main', '', 0, .25, 1, 1)
    bottom = R.TPad('bottom', '', 0, 0, 1, .25)
    for pad in (main,bottom):
        pad.SetLeftMargin(.12 if is_mass else .14)
        pad.SetRightMargin(.05)
        pad.Draw()
    main.SetTopMargin(.08)
    main.SetBottomMargin(.01)
    main.SetLogy()
    bottom.SetTopMargin(.01)
    bottom.SetBottomMargin(.35)
    main.cd()
    ymax = max(float(total.max()), float((counts+high_error).max()))
    if is_mass:
        ymin = max(.05, float(total.min())*(.25 if zoom else .025))
        ymax *= 1.5 if not zoom else 2.1
    else:
        ymin = .001 if not zoom else max(.05, float(total.min())*.12)
        ymax *= 2.2 if not zoom else 8.
    frame = main.DrawFrame(low, ymin, high, ymax)
    style_axis(frame, is_mass, False, width)
    data.Draw('P SAME')

    curves = [('Total fit',total,R.kBlue)]
    if is_mass:
        curves.append(('Signal',prompt+nonprompt,R.kRed))
        legend = R.TLegend(.705,.585,.93,.895)
    else:
        curves.extend([('Prompt J/#psi',prompt,R.kRed),('Non-prompt J/#psi',nonprompt,R.kBlack)])
        legend = R.TLegend(.59,.10,.93,.425) if not zoom else R.TLegend(.655,.62,.94,.91)
    curves.append(('Background',background,R.kGreen))
    legend.SetTextSize(.039 if not zoom else .033)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.AddEntry(data,'Data','lpe')
    lines = []
    for label, density, color in curves:
        values = np.ascontiguousarray(np.maximum(density, ymin*.01))
        line = R.TGraph(len(points), points, values)
        line.SetLineColor(color)
        line.SetLineWidth(3)
        line.Draw('L SAME')
        legend.AddEntry(line,label,'l')
        lines.append(line)
    legend.Draw()
    main.RedrawAxis()
    bottom.cd()
    span = max(4.5, np.ceil(np.max(abs(pulls)))+.75)
    lower = bottom.DrawFrame(low,-span,high,span)
    style_axis(lower,is_mass,True,width)
    pull_data.Draw('P SAME')
    canvas.SaveAs(str(path))
    canvas.Close()
    return float(np.mean(pulls**2))


def residual_map(path, model, mass, ct):
    # Reproduce the earlier grouped diagnostic regions for comparison.
    mass_grid = np.linspace(2.5,3.5,161)
    ct_grid = np.concatenate([np.linspace(a,b,n,endpoint=False) for a,b,n in
        [(-.03,-.008,11),(-.008,.008,80),(.008,.02,12),(.02,.12,40)]]+[[.12]])
    mass_edges = mass_grid[np.searchsorted(mass_grid,[2.5,2.6,2.7,2.8,2.9,2.98,3.02,
        3.05,3.07,3.09,3.11,3.13,3.16,3.20,3.25,3.35,3.5])]
    ct_edges = ct_grid[np.searchsorted(ct_grid,[-.03,-.01,-.005,-.002,-.001,
        0,.001,.002,.005,.01,.02,.04,.07,.095,.12])]
    observed = np.histogram2d(mass,ct,bins=(mass_edges,ct_edges))[0]
    components = model.rectangles(mass_edges,ct_edges)
    expected = components.sum(axis=0)
    assert observed.sum()==len(mass)
    pulls = (observed-expected)/np.sqrt(expected)
    left, bottom = np.meshgrid(mass_edges[:-1],ct_edges[:-1],indexing='ij')
    right, top = np.meshgrid(mass_edges[1:],ct_edges[1:],indexing='ij')
    cells = (left,right,bottom,top,observed,*components,expected,pulls)
    np.savetxt(path.with_suffix('.csv'), np.column_stack([x.ravel() for x in cells]),
               delimiter=',',fmt='%.16g',comments='',
               header='mass_low,mass_high,ct_low,ct_high,data,prompt,nonprompt,background,total,pull')
    canvas = R.TCanvas('map','',1000,700)
    canvas.SetLeftMargin(.12)
    canvas.SetBottomMargin(.15)
    canvas.SetRightMargin(.15)
    canvas.SetTopMargin(.07)
    R.TColor.CreateGradientColorTable(3, array('d',[0.,.5,1.]), array('d',[.06,1.,.73]),
                                      array('d',[.26,1.,.07]), array('d',[.57,1.,.12]), 101)
    R.gStyle.SetNumberContours(100)
    hist = R.TH2D('residuals',';Mass bin lower edge [GeV];c#tau bin lower edge [cm];Pearson pull',
                  len(mass_edges)-1,0,len(mass_edges)-1,len(ct_edges)-1,0,len(ct_edges)-1)
    hist.SetDirectory(0)
    for i, m in enumerate(mass_edges[:-1]):
        hist.GetXaxis().SetBinLabel(i+1,f'{m:.3f}')
        for j, t in enumerate(ct_edges[:-1]):
            hist.GetYaxis().SetBinLabel(j+1,f'{t:.3f}')
            hist.SetBinContent(i+1,j+1,pulls[i,j])
    hist.SetMinimum(-5.)
    hist.SetMaximum(5.)
    hist.GetXaxis().SetLabelSize(.032)
    hist.GetYaxis().SetLabelSize(.038)
    hist.GetYaxis().SetTitleOffset(1.45)
    hist.GetXaxis().SetTitleOffset(1.25)
    hist.Draw('COLZ')
    canvas.SaveAs(str(path))
    canvas.Close()
    return dict(grouped_mean_pull2=float(np.mean(pulls**2)),max_abs_pull=float(abs(pulls).max()),
                expected_below_five=int((expected<5).sum()))


def draw_all(folder, model, mass, ct):
    folder.mkdir(exist_ok=True, parents=True)
    result = {}
    for label, axis, limits, bins, zoom in [
        ('JpsiMass','mass',(2.5,3.5),100,False),
        ('JpsiCtau','ct',(-.03,.12),100,False),
        ('JpsiMassDetail','mass',(3.14,3.20),6,True),
        ('JpsiCtauZoom','ct',(-.005,.005),50,True)]:
        result[label+'_mean_pull2'] = projection(folder/(label+'.png'),model,
            mass if axis=='mass' else ct,axis,limits,bins,zoom)
    result.update(residual_map(folder/'pulls.png',model,mass,ct))
    return result
