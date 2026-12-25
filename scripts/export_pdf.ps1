# Uses Microsoft Word to fill in the Table of Contents, List of Figures and List of
# Tables (page numbers), saves the .docx and exports the PDF.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\export_pdf.ps1
param(
    [string]$Docx = "reports\Lung_Cancer_Risk_Prediction_Report.docx",
    [string]$Pdf  = "reports\Lung_Cancer_Risk_Prediction_Report.pdf"
)
$Docx = (Resolve-Path $Docx).Path
$Pdf  = Join-Path (Split-Path $Docx) (Split-Path $Pdf -Leaf)

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx)
    # TOC 1, TOC 2, Table of Figures: single-spaced entries (built-in style ids)
    foreach ($id in @(-20, -21, -36)) {
        $pf = $doc.Styles.Item($id).ParagraphFormat
        $pf.LineSpacingRule = 0          # wdLineSpaceSingle
        $pf.SpaceBefore = 0
        $pf.SpaceAfter = 1
        $doc.Styles.Item($id).Font.Name = "Times New Roman"
        $doc.Styles.Item($id).Font.Size = 12
    }
    $doc.Fields.Update() | Out-Null                     # SEQ caption numbers
    foreach ($t in $doc.TablesOfContents) { $t.Update() | Out-Null }
    foreach ($t in $doc.TablesOfFigures)  { $t.Update() | Out-Null }
    $doc.Repaginate()
    foreach ($t in $doc.TablesOfContents) { $t.UpdatePageNumbers() | Out-Null }
    foreach ($t in $doc.TablesOfFigures)  { $t.UpdatePageNumbers() | Out-Null }
    $doc.Save()
    $doc.ExportAsFixedFormat($Pdf, 17)                 # 17 = wdExportFormatPDF
    $pages = $doc.ComputeStatistics(2)                 # 2 = wdStatisticPages
    Write-Output "Pages: $pages"
    Write-Output "PDF:   $Pdf"
    $doc.Close([ref]0)
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
