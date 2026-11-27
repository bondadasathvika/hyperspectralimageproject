import createPlotlyComponent from 'react-plotly.js/factory'
import Plotly from 'plotly.js-dist-min'

const PlotlyPlot = createPlotlyComponent(Plotly)

/** Plotly with the app's dark styling. Used for the separability heat-map. */
export function Plot({ data, layout = {}, height = 420 }: { data: any[]; layout?: Record<string, any>; height?: number }) {
  return (
    <PlotlyPlot
      data={data}
      layout={{
        height, autosize: true, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#a9b4c4', size: 11, family: 'Segoe UI, sans-serif' }, margin: { l: 110, r: 20, t: 10, b: 110 },
        ...layout,
      }}
      config={{ displaylogo: false, responsive: true }}
      style={{ width: '100%' }}
      useResizeHandler
    />
  )
}
