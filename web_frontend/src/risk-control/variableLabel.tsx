const scriptPart = /([_^][A-Za-z]+(?:,[A-Za-z]+)*)/g

export function variableLabel(text: string) {
  return text.split(scriptPart).map((part, index) => {
    if (part.startsWith('_')) return <sub key={index}>{part.slice(1)}</sub>
    if (part.startsWith('^')) return <sup key={index}>{part.slice(1)}</sup>
    return part
  })
}

// Canvas legends use ECharts rich text; headings, tables and hover cards use native HTML.
export const variableLegend = {
  formatter: (text: string) => text.replace(scriptPart, part =>
    '{' + (part.startsWith('_') ? 'sub' : 'sup') + '|' + part.slice(1) + '}'),
  rich: {
    sub: {fontSize: 9, verticalAlign: 'bottom' as const, padding: [4, 0, 0, 0]},
    sup: {fontSize: 9, verticalAlign: 'top' as const, padding: [0, 0, 4, 0]},
  },
}
