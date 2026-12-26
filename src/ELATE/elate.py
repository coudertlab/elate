# -*- coding: utf-8 -*-

import json
import math
import os
import platform
import random
import re
import sys
import time

from collections import OrderedDict
from html import escape
from io import StringIO
import requests

from ELATE import elastic
from .analysis import analyze
from .sampling import sample_polar, sample_surface

__author__ = "Romain Gaillac and François-Xavier Coudert"
__version__ = "2026.12.25"
__license__ = "MIT"


def removeHTMLTags(s):
    """Remove HTML tags, notably for use as page title"""
    return re.sub('<[^<]+?>', '', s)


def finishWebPage(outbuffer):
    """ Write the footer and finish the page """

    print('<div id="footer" class="content">')
    print('Code version: ' + __version__ + ' (running on Python ' + platform.python_version() + ')<br/>')
    print('<script type="text/javascript">var endTime = %.12g;' % time.perf_counter())
    print('document.write("Execution time: " + (endTime-startTime).toFixed(3) + " seconds<br/>");')
    print('if(typeof isOrtho !== \'undefined\') document.write("Specific (faster) code for orthorhombic case was used.");')
    print('</script></div>')
    print('</div>')
    print('</body></html>')
    return outbuffer.getvalue()


def writeHeader(outbuffer, title="Elastic Tensor Analysis"):
    """ Write the header of the HTML page """

    print("""
    <!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN" "http://www.w3.org/TR/xhtml1/DTD/xhtml1-strict.dtd">
    <html>
    <head>
        <title>%s</title>
        <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" />
        <link rel="stylesheet" type="text/css" href="/default.css" />
        <link rel="stylesheet" type="text/css" href="https://cdn.jsdelivr.net/npm/jsxgraph@1.8.0/distrib/jsxgraph.css" />
        <script src="https://cdn.jsdelivr.net/npm/jsxgraph@1.8.0/distrib/jsxgraphcore.js"></script>
        <script src="https://cdn.plot.ly/plotly-2.30.0.min.js" charset="utf-8"></script>
        <script src="https://ajax.googleapis.com/ajax/libs/jquery/3.7.1/jquery.min.js"></script>
        </head>
    """ % (title))


# printTitle writes the introduction of Elate
def printTitle(outbuffer, title="Elastic Tensor Analysis"):
    writeHeader(outbuffer, title)
    print("""
        <body>

        <div class="content">
        <h1><a href="/elate">ELATE: Elastic tensor analysis</a></h1>

        <p>Welcome to ELATE, the online tool for analysis of elastic tensors, developed by <b>Romain Gaillac</b> and <b><a
        href="https://coudert.name/fx.html" target="_blank" rel="noreferrer">François-Xavier Coudert</a></b> at <a
        href="https://coudert.name/" target="_blank" rel="noreferrer">CNRS / Chimie ParisTech</a>. <br/> If you use the
        software in published results (paper, conference, etc.), please cite the <a
        href="https://doi.org/10.1088/0953-8984/28/27/275201" target="_blank" rel="noreferrer">corresponding paper</a>
        (<em>J. Phys. Condens. Matter</em>, 2016, 28, 275201) and give the website URL.</p>

        <p>ELATE is <a href="https://github.com/fxcoudert/elate" target="_blank" rel="noreferrer">open source software</a>.
        Any queries or comments are welcome at
    <script type="text/javascript">
    //<![CDATA[
    var c_="";for(var o5=0;o5<411;o5++)c_+=String.fromCharCode(("s%oz65j5>oJ.~~vs!Kt00}.~|}{\\"$s~%}!s0Kv#\\"wv<s!~tjjK{j5wo#zH}<j5s!z~qo6s~=u=i:00ikk>97a6!#|w<u!t{}vQ!o}Qsr?6F8G9:B8D9>@?7>a9!#|w<u!t{}vQ!o}QsrB67Dj59}qr$!s8#vq{wsw~;!oAA\\"wA#qsj5v!<~sozsq=6=A:u00970i0<ikk>a9!#|w<u!t{}vQ!o}QsrA69DDD>:E\\'7@<7s!z~qo6sjj==8:uN070j59j5jj.0|}}{\\"$}s#$0Kv#\\"wv<s!Ktj5jjj5jjL0\\'t14>O>>DBqI$}sr#!14>>>>BDqIwvw{sO~;!o\\"ws#vq14>>B>ID!t=JLo<j5s!z~qo6sO=u=0:705<!s~zoqs6=6<76<7=u:02@2?07<\\"$p\\"#!6?77".charCodeAt(o5)-(14)+0x3f)%(2*6+83)+64-32);document.write(eval(c_))
    //]]>
    </script>
        </p>
    """)


# 3D plot functions
################################################################################################

def write3DPlotData(dataX, dataY, dataZ, dataR, n, opacity=1.0):

    showcont = "true"
    if (opacity != 1.0):
        showcont = "false"
    if (n == 1):
        js = OrderedDict([
            ("x", dataX),
            ("y", dataY),
            ("z", dataZ),
            ("text", dataR),
            ("showscale", "false"),
            ("colorscale", "[[\'0\',\'rgb(22,136,51)\'],[\'0.125\',\'rgb(61,153,85)\'],[\'0.25\',\'rgb(121,178,136)\'],[\'0.375\',\'rgb(181,204,187)\'],[\'0.5\',\'rgb(195,230,200)\'],[\'0.625\',\'rgb(181,204,187)\'],[\'0.75\',\'rgb(121,178,136)\'],[\'0.875\',\'rgb(61,153,85)\'],[\'1\',\'rgb(22,136,51)\']]"),
            ("zsmooth", "'fast'"),
            ("type", "'surface'"),
            ("hoverinfo", "'text'"),
            ("opacity", opacity),
            ("contours", "{x :{ show:"+showcont+", color: 'rgb(192,192,192)'},y :{ show:"+showcont+", color: 'rgb(192,192,192)'},z :{ show:"+showcont+", color: 'rgb(192,192,192)'}}")
        ])

    if (n == 2):
        js = OrderedDict([
            ("x", dataX),
            ("y", dataY),
            ("z", dataZ),
            ("text", dataR),
            ("showscale", "false"),
            ("colorscale", "[[\'0\',\'rgb(180,4,38)\'],[\'0.125\',\'rgb(222,96,77)\'],[\'0.25\',\'rgb(244,154,123)\'],[\'0.375\',\'rgb(245,196,173)\'],[\'0.5\',\'rgb(246,216,201)\'],[\'0.625\',\'rgb(245,196,173)\'],[\'0.75\',\'rgb(244,154,123)\'],[\'0.875\',\'rgb(222,96,77)\'],[\'1\',\'rgb(180,4,38)\']]"),
            ("zsmooth", "'fast'"),
            ("type", "'surface'"),
            ("hoverinfo", "'text'"),
            ("opacity", opacity),
            ("contours", "{x :{ show:"+showcont+", color: 'rgb(192,192,192)'},y :{ show:"+showcont+", color: 'rgb(192,192,192)'},z :{ show:"+showcont+", color: 'rgb(192,192,192)'}}")
        ])

    if (n == 3):
        js = OrderedDict([
            ("x", dataX),
            ("y", dataY),
            ("z", dataZ),
            ("text", dataR),
            ("showscale", "false"),
            ("colorscale", "[[\'0\',\'rgb(59,76,192)\'],[\'0.125\',\'rgb(98,130,234)\'],[\'0.25\',\'rgb(141,176,254)\'],[\'0.375\',\'rgb(184,208,249)\'],[\'0.5\',\'rgb(207,223,250)\'],[\'0.625\',\'rgb(184,208,249)\'],[\'0.75\',\'rgb(141,176,254)\'],[\'0.875\',\'rgb(98,130,234)\'],[\'1\',\'rgb(59,76,192)\']]"),
            ("zsmooth", "'fast'"),
            ("type", "'surface'"),
            ("hoverinfo", "'text'"),
            ("opacity", opacity),
            ("contours", "{x :{ show:"+showcont+", color: 'rgb(192,192,192)'},y :{ show:"+showcont+", color: 'rgb(192,192,192)'},z :{ show:"+showcont+", color: 'rgb(192,192,192)'}}")
        ])

    print(json.dumps(js, indent=3).replace('\"', '') + ";")


# The colors, opacity and hover labels belong to the web presentation.
_SURFACE_STYLE = {
    "value": (1, 1.0), "positive": (1, 1.0), "negative": (2, 1.0),
    "minimum": (1, 1.0), "maximum": (3, 0.5),
    "negative_minimum": (2, 0.5), "positive_minimum": (1, 1.0),
}


def _surface_labels(surface, property_name, branch):
    """Format the sampled property and direction for Plotly's hover text."""
    scale = 100 if property_name == "poisson" else 10
    if property_name == "young":
        prefix, unit = "'E = ", " GPa"
    elif property_name == "compressibility":
        prefix = "'β = -" if branch == "negative" else "'β = "
        unit = " TPa'+'-1'.sup()+'"
    else:
        symbol = "G" if property_name == "shear" else "ν"
        bound = "max" if branch == "maximum" else "min"
        prefix = f"'{symbol}'+'{bound}'.sub()+' = "
        unit = "GPa" if property_name == "shear" else ""

    def degrees(angle):
        return int(scale * angle * 180 / math.pi) / scale

    def label(value, theta, phi):
        if branch == "negative":
            value = abs(value)
        return f"{prefix}{int(scale * value) / scale}{unit}, θ = {theta}°, φ = {phi}°'"

    azimuths = [degrees(phi) for phi in surface.phi]
    return [[label(value, theta, phi) for value, phi in zip(row, azimuths)]
            for theta, row in zip(map(degrees, surface.theta), surface.values)]


def _plot_surfaces(tensor, property_name, legend):
    surfaces = sample_surface(tensor, property_name)
    i = random.randint(0, 100000)
    print('<div class="plot3D">')
    print('<div id="box%d" style="width: 600px; height: 600px; display:block;"></div>' % i)
    print('</div>')
    print('<script type="text/javascript">')
    traces = []
    for index, (branch, surface) in enumerate(surfaces.items(), 1):
        trace = "trace" if len(surfaces) == 1 else f"trace{index}"
        traces.append(trace)
        print(f"var {trace} =")
        labels = _surface_labels(surface, property_name, branch)
        write3DPlotData(surface.x.tolist(), surface.y.tolist(), surface.z.tolist(),
                        labels, *_SURFACE_STYLE[branch])
    print("var data = [" + ", ".join(traces) + "]")
    print("var layout =")
    title = "'" + legend.replace("'", "\\'") + "'"
    layout = {"title": title, "width": "650", "height": "700", "autosize": "false",
              "autorange": "true", "margin": "{l: 65, r: 50, b: 65, t: 90}"}
    print(json.dumps(layout, indent=3).replace('\\\\', '\\').replace('"', '') + ";")
    print("Plotly.newPlot('box%d',data,layout);" % i)
    print('</script>')


# Polar plot functions
################################################################################################

_CURVE_COLORS = {
    "value": "#009010", "positive": "green", "negative": "red",
    "minimum": "green", "maximum": "blue",
    "negative_minimum": "red", "positive_minimum": "green",
}


def _write_coordinates(name, values):
    """Write a complete coordinate array over two lines."""
    mid = len(values) // 2
    print(f"var {name} = [")
    print(",".join("%.5f" % value for value in values[:mid]) + ",")
    print(",".join("%.5f" % value for value in values[mid:]))
    print("];")


def _plot_curves(curves, maxrad, legend, size=300):
    i = random.randint(0, 100000)
    print('<div class="plot">')
    print('<div id="box%d" class="jxgbox" style="width: %dpx; height: %dpx; display:inline-block;"></div>' % (i, size, size))
    print('<br />%s</div>' % legend)
    print('<script type="text/javascript">')
    print("var b = JXG.JSXGraph.initBoard('box%d', {boundingbox: [-%f, %f, %f, -%f], axis:true, showcopyright: 0});"
          % (i, maxrad, maxrad, maxrad, maxrad))

    commands = []
    for index, (branch, curve) in enumerate(curves.items(), 1):
        suffix = "" if len(curves) == 1 else str(index)
        _write_coordinates("dataX" + suffix, curve.x)
        _write_coordinates("dataY" + suffix, curve.y)
        color = _CURVE_COLORS[branch]
        commands.append(f"b.create('curve', [dataX{suffix},dataY{suffix}], {{strokeColor:'{color}', strokeWidth: 2}});")
    for command in commands:
        print(command)
    print('</script>')


def _plot_planes(tensor, property_name, maxrad, legend):
    for plane in ("xy", "xz", "yz"):
        curves = sample_polar(tensor, property_name, plane)
        _plot_curves(curves, maxrad, f"{legend} in ({plane}) plane")


################################################################################################


# Materials Project URL
urlBase = 'https://api.materialsproject.org'


def queryMaterials(query, mapiKey):
    """Return a list of material IDs for a given query string"""

    # If the query is a material ID, return it
    if query[0:3] == "mp-":
        return 1, [query]

    # We accept either a chemical system or a formula
    if '-' in query:
        query = 'chemsys=' + query
    else:
        query = 'formula=' + query

    try:
        r = requests.get(f'{urlBase}/materials/summary/?{query}&deprecated=false&_fields=has_props,material_id,formula_pretty',
                         headers={'X-API-KEY': mapiKey, 'accept': 'application/json'}, timeout=4)
        resp = r.json()
    except Exception as e:
        print(str(e), file=sys.stderr)
        return 0, []

    if 'meta' not in resp or resp['meta']['total_doc'] == 0:
        return 0, []

    # Return the total number of hits, and the first page of results
    return resp['meta']['total_doc'], resp['data']


def queryElasticity(mat, mapiKey):
    """Return elastic properties for a given material ID, using so-called 'new API'"""

    try:
        r = requests.get(f'{urlBase}/materials/elasticity/?material_ids={mat}&&_fields=elastic_tensor,material_id,formula_pretty',
                         headers={'X-API-KEY': mapiKey, 'accept': 'application/json'}, timeout=4)
        resp = r.json()
    except Exception as e:
        print(str(e), file=sys.stderr)
        return None


    if resp["meta"]["total_doc"] == 0:
        return None
    if resp["meta"]["total_doc"] > 1:
        raise(Exception("Multiple results returned"))

    return resp["data"][0]



def ELATE_MaterialsProject(query, mapiKey):
  """Call ELATE with a query from the Materials Project"""

  # If we were directly given a material ID, or there is a simple match
  nres, materials = queryMaterials(query, mapiKey)
  if len(materials) == 1:
    r = queryElasticity(query, mapiKey)

    if r and 'elastic_tensor' in r:
      tensor = r["elastic_tensor"]["ieee_format"]
      return ELATE(tensor, '%s (Materials Project id <a href="%s%s" target="_blank">%s</a>)' % (r["formula_pretty"], "https://www.materialsproject.org/materials/", r["material_id"], r["material_id"]))

  # Otherwise, run the MP query, list the matches and let the user choose
  sys.stdout = outbuffer = StringIO()
  printTitle(outbuffer, "ELATE: Elastic tensor analysis")
  print('<h2>Query from the Materials Project database</h2>')

  # Either there was no match, or a single match with no elastic data
  if len(materials) <= 1:
    print("""<p>
            Your query for <tt style="background-color: #e0e0e0;">%s</tt> from the <a href="https://materialsproject.org"
            target="_blank" rel="noreferrer">Materials Project</a> database has returned a total of zero result.
            Or is it zero results? In any case, we are very sorry.</p>

            <p>If you wish, you can try another query here:
            <form name="elastic" action="/elate/mp" method="get">
              <input type="text" name="query" style="font-family:sans-serif; width: 20em;">
              <input type="submit" style="font-size: 100%%; color: #b02020;" value="Submit query">
            </form>
            or go back to our <a href="/elate">main page</a>.
            </p>""" % (query))
    return finishWebPage(outbuffer)


  print("""<p>Your query for <tt style="background-color: #e0e0e0;">%s</tt> from the <a
           href="https://materialsproject.org" target="_blank" rel="noreferrer">Materials Project</a> database
           has returned %d results.""" % (query, nres))

  if len(materials) < nres:
    print(f'Below is a table of the {len(materials)} first matches.')

  print("<table><tr><th>Identifier</th><th>Formula</th><th>Elastic data</th></tr>")
  for mat in materials:
    mid = mat['material_id']
    print('<tr><td><a href="https://www.materialsproject.org/materials/%s" target="_blank" rel="noreferrer">%s</a></td><td>%s</td>' % (mid, mid, mat["formula_pretty"]))
    if mat['has_props'].get('elasticity'):
      print('<td>Elastic data available, <a href="/elate/mp?%s" target="_blank" rel="noreferrer">perform analysis</a></td></tr>' % (mid))
    else:
      print('<td>No elastic data available</td></tr>')
  print("</table>")

  return finishWebPage(outbuffer)


def _read_tensor(matrix, *, require_3d=False):
    """Report input errors and flag the optimized implementation in the page footer."""
    try:
        tensor = elastic.from_matrix(matrix)
        if require_3d and tensor.is2D():
            raise ValueError("3D plots require a 6 by 6 stiffness matrix")
    except ValueError as exc:
        print('<div class="error">Invalid stiffness matrix: ')
        print(escape(str(exc)))
        if matrix is not None:
            print('<pre>' + escape(str(matrix)) + '</pre>')
        print('</div>')
        print('<input action="action" type="button" value="Go back" onclick="window.history.go(-1); return false;" />')
        return None

    if isinstance(tensor, elastic.ElasticOrtho):
        print('<script type="text/javascript">var isOrtho = 1;</script>')
    return tensor


def ELATE(matrix, sysname):
    """
    ELATE is the main function, interprets the matrix for 2D or 3D material,
    and dispatches the work to specialized functions.
    """

    # Redirect output to out string buffer
    sys.stdout = outbuffer = StringIO()

    # Start timing
    print('<script type="text/javascript">var startTime = %.12g</script>' % time.perf_counter())
    sysname_sanitized = removeHTMLTags(sysname).strip()
    printTitle(outbuffer, "Elastic analysis of " + sysname_sanitized)

    elas = _read_tensor(matrix)
    if elas is None:
        return finishWebPage(outbuffer)

    result = analyze(elas)
    if result.dimension == 2:
        return ELATE_main_2D(elas, result, sysname, outbuffer)
    return ELATE_main_3D(elas, result, matrix, sysname, outbuffer)


def _print_anisotropy(result):
    def cell(ratio, spec):
        value = "&infin;" if math.isinf(ratio) else format(ratio, spec)
        return f'<td colspan="2">{value}</td>'

    cells = cell(result.young.anisotropy, "8.4g")
    if result.compressibility is not None:
        cells += cell(result.compressibility.anisotropy, "8.4f")
    cells += cell(result.shear.anisotropy, "8.4g")
    cells += cell(result.poisson.anisotropy, "8.4f")
    print(f'<tr><td>Anisotropy</td>{cells}<td>Anisotropy</td></tr>')


def ELATE_main_2D(elas, result, sysname, outbuffer):
    """Display the numerical summary and polar plots for a 2D material."""

    print('<h2>Summary of the properties (2D material)</h2>')

    displayname = " of " + sysname if len(sysname) else ""
    print('<h3>Input: stiffness matrix (coefficients in N/m)%s</h3>' % (displayname))
    print('<pre>')
    for i in range(3):
        print(("   " + 3 * "%7.5g  ") % tuple(elas.CVoigt[i]))
    print('</pre>')

    print('''<h3>Eigenvalues of the stiffness matrix</h3>
    <table><tr>
    <th>&lambda;<sub>1</sub></th>
    <th>&lambda;<sub>2</sub></th>
    <th>&lambda;<sub>3</sub></th>
    </tr><tr>''')
    print((3 * '<td>%7.5g N/m</td>') % result.eigenvalues)
    print('</tr></table>')

    if not result.stable:
        print('<div class="error">The stiffness matrix is not positive definite. The crystal is mechanically unstable.<br/>')
        print('No further analysis will be performed.</div>')
        return finishWebPage(outbuffer)

    extrema = (*result.young, *result.shear, *result.poisson)

    print("""<h3>Variations of the elastic moduli</h3>
                <table>
                <tr><td></td><th colspan="2">Young's modulus</th>
                <th colspan="2">Shear modulus</th>
                <th colspan="2">Poisson's ratio</th></tr>
                <tr><td></td><th><em>E</em><sub>min</sub></th><th><em>E</em><sub>max</sub></th>
                <th><em>G</em><sub>min</sub></th><th><em>G</em><sub>max</sub></th>
                <th>&nu;<sub>min</sub></th><th>&nu;<sub>max</sub></th><th></th></tr>""")

    print(('<tr><td>Value</td><td>%8.5g N/m</td><td>%8.5g N/m</td>'
           + '<td>%8.5g N/m</td><td>%8.5g N/m</td>'
           + '<td>%.5g</td><td>%.5g</td><td>Value</td></tr>') % tuple(point.value for point in extrema))

    _print_anisotropy(result)

    print('<tr><td>Angle</td>')
    for point in extrema:
        print('<td>%.2f°</td>' % math.degrees(point.angles[0]))
    print('<td>Axis</td></tr></table>')

    print("<h2>Spatial dependence of Young's modulus</h2>")
    m = 1.2 * result.young.maximum.value
    _plot_curves(sample_polar(elas, "young"), m, "Young's modulus", size=500)

    print("<h2>Spatial dependence of shear modulus</h2>")
    m = 1.2 * result.shear.maximum.value
    _plot_curves(sample_polar(elas, "shear"), m, "Shear modulus", size=500)

    print("<h2>Spatial dependence of Poisson's ratio</h2>")
    m = 1.2 * max(abs(point.value) for point in result.poisson)
    _plot_curves(sample_polar(elas, "poisson"), m, "Poisson's ratio", size=500)

    return finishWebPage(outbuffer)


def ELATE_main_3D(elas, result, matrix, sysname, outbuffer):
    """Display the numerical summary and polar plots for a 3D material."""

    # NumPy's display format cannot be parsed back by the 3D plot forms.
    if not isinstance(matrix, str):
        matrix = json.dumps(elas.CVoigt.tolist())

    print('<h2>Summary of the properties (3D material)</h2>')

    print('<h3>Input: stiffness matrix (coefficients in GPa) of %s</h3>' % (sysname))
    print('<pre>')
    for i in range(6):
        print(("   " + 6 * "%7.5g  ") % tuple(elas.CVoigt[i]))
    print('</pre>')

    avg = result.averages
    if avg is not None:
        print('<h3>Average properties</h3>')
        print("<table><tr><th>Averaging scheme</th><th>Bulk modulus</th><th>Young's modulus</th>"
              "<th>Shear modulus</th><th>Poisson's ratio</th></tr>")
        for name, label, moduli in (("Voigt", "V", avg.voigt), ("Reuss", "R", avg.reuss), ("Hill", "H", avg.hill)):
            print(f'<tr><td>{name}</td>'
                  f'<td><em>K</em><sub>{label}</sub> = {moduli.bulk:7.5g} GPa</td>'
                  f'<td><em>E</em><sub>{label}</sub> = {moduli.young:7.5g} GPa</td>'
                  f'<td><em>G</em><sub>{label}</sub> = {moduli.shear:7.5g} GPa</td>'
                  f'<td><em>&nu;</em><sub>{label}</sub> = {moduli.poisson:.5g}</td></tr>')
        print('</table>')

    print('''<h3>Eigenvalues of the stiffness matrix</h3>
    <table><tr>
    <th>&lambda;<sub>1</sub></th>
    <th>&lambda;<sub>2</sub></th>
    <th>&lambda;<sub>3</sub></th>
    <th>&lambda;<sub>4</sub></th>
    <th>&lambda;<sub>5</sub></th>
    <th>&lambda;<sub>6</sub></th>
    </tr><tr>''')
    print((6 * '<td>%7.5g GPa</td>') % result.eigenvalues)
    print('</tr></table>')

    if not result.stable:
        print('<div class="error">The stiffness matrix is not positive definite. The crystal is mechanically unstable.<br/>')
        print('No further analysis will be performed.</div>')
        return finishWebPage(outbuffer)

    extrema = (*result.young, *result.compressibility, *result.shear, *result.poisson)

    print("""<h3>Variations of the elastic moduli</h3>
                <table>
                <tr><td></td><th colspan="2">Young\'s modulus</th><th colspan="2">Linear compressibility</th>
                <th colspan="2">Shear modulus</th><th colspan="2">Poisson\'s ratio</th><th></th></tr>
                <td></td><th><em>E</em><sub>min</sub></th><th><em>E</em><sub>max</sub></th>
                <th>&beta;<sub>min</sub></th><th>&beta;<sub>max</sub></th><th><em>G</em><sub>min</sub></th><th><em>G</em><sub>max</sub></th>
                <th>&nu;<sub>min</sub></th><th>&nu;<sub>max</sub></th><th></th></tr>""")

    print(('<tr><td>Value</td><td>%8.5g GPa</td><td>%8.5g GPa</td>'
           + '<td>%8.5g TPa<sup>&ndash;1</sup></td><td>%8.5g TPa<sup>&ndash;1</sup></td>'
           + '<td>%8.5g GPa</td><td>%8.5g GPa</td>'
           + '<td>%.5g</td><td>%.5g</td><td>Value</td></tr>') % tuple(point.value for point in extrema))

    _print_anisotropy(result)

    print('<tr><td>Axis</td>')
    for point in extrema:
        axis = elastic.loading_direction(*point.angles[:2])
        print('<td>%.4f<br />%.4f<br />%.4f</td>' % tuple(axis))
    print('<td>Axis</td></tr>')

    print('<tr><td></td><td></td><td></td><td></td><td></td>')
    for point in (*result.shear, *result.poisson):
        axis = elastic.transverse_direction(*point.angles)
        print('<td>%.4f<br />%.4f<br />%.4f</td>' % tuple(axis))
    print('<td>Second axis</td></tr></table>')

    print("<h2>Spatial dependence of Young's modulus</h2>")
    print("""<form id="elastic" action="/wait3D" method="post" target="_blank">
                <textarea name="matrix" style="display: none;">%s</textarea>
                <textarea name="sysname" style="display: none;">%s</textarea>
                <textarea name="job" style="display: none;">%s</textarea>
                <br /><input type="submit" style="font-size: 100%%; color: #b02020;" value="Visualize in 3D">
            </form>""" % (matrix, sysname, "young"))
    m = 1.2 * result.young.maximum.value
    _plot_planes(elas, "young", m, "Young's modulus")

    print("<h2>Spatial dependence of linear compressibility</h2>")
    print("""<form id="elastic" action="/wait3D" method="post" target="_blank">
                <textarea name="matrix" style="display: none;">%s</textarea>
                <textarea name="sysname" style="display: none;">%s</textarea>
                <textarea name="job" style="display: none;">%s</textarea>
                <br /><input type="submit" style="font-size: 100%%; color: #b02020;" value="Visualize in 3D">
            </form>""" % (matrix, sysname, "lc"))
    m = 1.2 * max(abs(point.value) for point in result.compressibility)
    _plot_planes(elas, "compressibility", m, "linear compressibility")

    print("<h2>Spatial dependence of shear modulus</h2>")
    print("""<form id="elastic" action="/wait3D" method="post" target="_blank">
                <textarea name="matrix" style="display: none;">%s</textarea>
                <textarea name="sysname" style="display: none;">%s</textarea>
                <textarea name="job" style="display: none;">%s</textarea>
                <br /><input type="submit" style="font-size: 100%%; color: #b02020;" value="Visualize in 3D">
            </form>""" % (matrix, sysname, "shear"))
    m = 1.2 * result.shear.maximum.value
    _plot_planes(elas, "shear", m, "Shear modulus")

    print("<h2>Spatial dependence of Poisson's ratio</h2>")
    print("""<form id="elastic" action="/wait3D" method="post" target="_blank">
                <textarea name="matrix" style="display: none;">%s</textarea>
                <textarea name="sysname" style="display: none;">%s</textarea>
                <textarea name="job" style="display: none;">%s</textarea>
                <br /><input type="submit" style="font-size: 100%%; color: #b02020;" value="Visualize in 3D">
            </form>""" % (matrix, sysname, "poisson"))
    m = 1.2 * max(abs(point.value) for point in result.poisson)
    _plot_planes(elas, "poisson", m, "Poisson's ratio")

    print("</div>")
    return finishWebPage(outbuffer)


def wait3D(matrix, sysname, job):
    """Display a waiting page while we calculate a 3D plot"""

    sys.stdout = outbuffer = StringIO()
    writeHeader(outbuffer, "Young 3D for " + removeHTMLTags(sysname))

    print("""
    <div class="content">
    <img src="/loading.gif" alt="[loading]" />
    <p>Please wait while your 3D graph is loading… (it can take from 15 seconds up to a minute)</p>
    """)

    # Pass arguments
    print("""
    <form id="elastic" action="/plot3D" method="post" style="display: none;">
        <textarea name="matrix">%s</textarea>
        <textarea name="sysname">%s</textarea>
        <textarea name="job">%s</textarea>
        <input type="submit" value="">
    </form>""" % (matrix, sysname, job))

    # Reload immediately
    print("""
    <script type="text/javascript">
        window.onload = function(){
        setTimeout(function () {
            document.getElementById("elastic").submit();
                }, 100);
            };
    </script>""")

    return finishWebPage(outbuffer)


def plot3D(matrix, sysname, job):
    """Display a 3D plot"""

    # Dispatch to the specific function depending on type
    functions = {'young': YOUNG3D, 'lc': LC3D, 'shear': SHEAR3D, 'poisson': POISSON3D}
    return functions[job](matrix, sysname)


# ELATE : basic usage of the tool, only 2D plots
# YOUNG3D : visualize Young's modulus in 3D
# LC3D : visualize Linear compressiblity in 3D
# SHEAR3D : visualize Shear modulus in 3D
# POISSON3D : visualize Poisson ratio in 3D
################################################################################################


def YOUNG3D(matrix, sysname):

    sys.stdout = outbuffer = StringIO()
    writeHeader(outbuffer, "Young 3D for " + removeHTMLTags(sysname))

    # Start timing
    print('<script type="text/javascript">var startTime = %.12g</script>' % time.perf_counter())
    print('<div class="content">')

    print("<h1> 3D Visualization of Young's modulus </h1>")
    elas = _read_tensor(matrix, require_3d=True)
    if elas is None:
        return finishWebPage(outbuffer)

    _plot_surfaces(elas, "young", "Young's modulus")

    print('<h3>Input: stiffness matrix (coefficients in GPa) of %s</h3>' % (sysname))
    print('<pre>')
    for i in range(6):
        print(("   " + 6 * "%7.5g  ") % tuple(elas.CVoigt[i]))
    print('</pre></div>')
    return finishWebPage(outbuffer)


def LC3D(matrix, sysname):

    sys.stdout = outbuffer = StringIO()
    writeHeader(outbuffer, "LC 3D for " + removeHTMLTags(sysname))

    # Start timing
    print('<script type="text/javascript">var startTime = %.12g</script>' % time.perf_counter())
    print('<div class="content">')

    print("<h1> 3D Visualization of Linear compressiblity </h1>")
    elas = _read_tensor(matrix, require_3d=True)
    if elas is None:
        return finishWebPage(outbuffer)

    _plot_surfaces(elas, "compressibility", "Linear compressiblity")

    print('<h3>Input: stiffness matrix (coefficients in GPa) of %s</h3>' % (sysname))
    print('<pre>')
    for i in range(6):
        print(("   " + 6 * "%7.5g  ") % tuple(elas.CVoigt[i]))
    print('</pre></div>')
    return finishWebPage(outbuffer)


def SHEAR3D(matrix, sysname):

    sys.stdout = outbuffer = StringIO()
    writeHeader(outbuffer, "Shear 3D for " + removeHTMLTags(sysname))

    # Start timing
    print('<script type="text/javascript">var startTime = %.12g</script>' % time.perf_counter())
    print('<div class="content">')

    print("<h1> 3D Visualization of Shear modulus </h1>")
    elas = _read_tensor(matrix, require_3d=True)
    if elas is None:
        return finishWebPage(outbuffer)

    _plot_surfaces(elas, "shear", "Shear modulus")

    print('<h3>Input: stiffness matrix (coefficients in GPa) of %s</h3>' % (sysname))
    print('<pre>')
    for i in range(6):
        print(("   " + 6 * "%7.5g  ") % tuple(elas.CVoigt[i]))
    print('</pre></div>')
    return finishWebPage(outbuffer)


def POISSON3D(matrix, sysname):

    sys.stdout = outbuffer = StringIO()
    writeHeader(outbuffer, "Poisson 3D for " + removeHTMLTags(sysname))

    # Start timing
    print('<script type="text/javascript">var startTime = %.12g</script>' % time.perf_counter())
    print('<div class="content">')

    print("<h1> 3D Visualization of Poisson's ratio </h1>")
    elas = _read_tensor(matrix, require_3d=True)
    if elas is None:
        return finishWebPage(outbuffer)

    _plot_surfaces(elas, "poisson", "Poisson's ratio")

    print('<h3>Input: stiffness matrix (coefficients in GPa) of %s</h3>' % (sysname))
    print('<pre>')
    for i in range(6):
        print(("   " + 6 * "%7.5g  ") % tuple(elas.CVoigt[i]))
    print('</pre></div>')
    return finishWebPage(outbuffer)
