program define datazoom_censo

syntax, years(numlist) ufs(str) original(str) saving(str) [comp pes fam dom both all english]

* `years' é lista de anos a extrair 
* `ufs' são as unidades da federação
* `original' são as pastas dos arquivos de microdados brutos
* `saving' é a pasta para salvar as novas bases
* `comp' especifica que será feita a compatibilização.
* `pes' indica arquivo de pessoas
* `dom' indica arquivo de domicilios
* `fam' indica arquivo de família disponível apenas para o ano 2000
* `both' indica arquivo de domicilios e pessoas merged
* `all' indica arquivo de domicilios, pessoas e família merged para o ano 2000
 
 display as result _newline "Tipo(s) de Registro:"
if "`pes'"~="" display as result " Pessoas"
if "`dom'"~="" display as result " Domicílios"
if "`fam'"~="" display as result " Famílias (2000)"
if "`both'"~="" {
	loc pes "pes"
	loc dom "dom"
	display as result " Domicílios e Pessoas"
}
if "`all'"~="" {
	loc pes "pes"
	loc dom "dom"
	loc fam "fam"
	display as result "Pessoas, Famílias e Domicílios (2000)"
}
/* Pastas para guardar arquivos da sessão */
cd `"`saving'"'

load_censo, years(`years') ufs(`ufs') original(`original') `comp' `pes' `fam' `dom' `both' `all' `english'

end