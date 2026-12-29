Write-Host "`n========== PROJECT FILES =========="
Get-ChildItem app,tests,scripts,artifacts,reports,docs -Recurse -File | Select-Object FullName
Write-Host "`n========== REQUIREMENTS =========="
Get-Content requirements.txt
Write-Host "`n========== TEST RESULTS =========="
python -m pytest -q
Write-Host "`n========== OLLAMA MODEL =========="
ollama list
Write-Host "`n========== API HEALTH =========="
try { Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json } catch { Write-Host "API not running" }
