$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\frontend"
if (!(Test-Path 'node_modules')) { throw 'Primero ejecuta npm install en frontend.' }
npm run dev
