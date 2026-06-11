// Highlight the active nav link based on current URL path
(function () {
    const path = window.location.pathname.replace(/\/$/, '') || '/';
    document.querySelectorAll('.nav-sidebar a').forEach(function (link) {
        const href = link.getAttribute('href').replace(/\/$/, '') || '/';
        if (href === path) {
            link.classList.add('active');
        }
    });
})();

// Census BR: filter, highlight, and count visible questions as the user types
(function () {
    const input = document.querySelector('input[name="input"]');
    const results = document.getElementById('census-results');
    const countEl = document.getElementById('search-count');
    if (!input || !results) return;

    const sections = Array.from(results.querySelectorAll('.census-section'));
    const originals = sections.map(function (s) { return s.innerHTML; });
    const total = sections.length;

    function escapeRegex(s) {
        return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }

    function highlightHTML(html, query) {
        return html.replace(/>([^<]*)</g, function (_, text) {
            var highlighted = text.replace(
                new RegExp('(' + escapeRegex(query) + ')', 'gi'),
                '<mark>$1</mark>'
            );
            return '>' + highlighted + '<';
        });
    }

    function filter() {
        const query = input.value.trim();
        const queryLower = query.toLowerCase();
        let visible = 0;

        sections.forEach(function (section, i) {
            if (!query) {
                section.innerHTML = originals[i];
                section.style.display = '';
                visible++;
            } else {
                const text = section.textContent.toLowerCase();
                const match = text.includes(queryLower);
                section.style.display = match ? '' : 'none';
                section.innerHTML = match ? highlightHTML(originals[i], query) : originals[i];
                if (match) visible++;
            }
        });

        if (countEl) {
            countEl.textContent = query
                ? visible + ' de ' + total + ' questões'
                : total + ' questões';
        }

        let noResults = results.querySelector('.no-results');
        if (visible === 0 && query) {
            if (!noResults) {
                noResults = document.createElement('p');
                noResults.className = 'no-results';
                results.appendChild(noResults);
            }
            noResults.textContent = 'Sem resultados para "' + query + '".';
        } else if (noResults) {
            noResults.remove();
        }
    }

    if (countEl) countEl.textContent = total + ' questões';

    input.addEventListener('input', filter);

    const btn = document.querySelector('button[value="search"]');
    if (btn) btn.addEventListener('click', filter);
})();
