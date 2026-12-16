# Linter estructural para revision_blocks.tex (sin LaTeX instalado):
# 1) pares \begin{env}/\end{env} anidados correctamente
# 2) balance de llaves por línea (ignorando \{ \})
# 3) claves: todo \ref/\eqref apunta a un \label definido; todo \cite a un \bibitem
import re
import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
lines = src.splitlines()

# --- 1) entornos ---
stack = []
envs = re.compile(r"\\(begin|end)\{([^}]*)\}")
ok = True
for i, line in enumerate(lines, 1):
    for m in envs.finditer(line):
        typ, env = m.group(1), m.group(2)
        if typ == "begin":
            stack.append((env, i))
        else:
            if not stack:
                print(f"L{i}: \\end{{{env}}} sin begin"); ok = False
            elif stack[-1][0] != env:
                print(f"L{i}: \\end{{{env}}} pero se esperaba \\end{{{stack[-1][0]}}} (abierto en L{stack[-1][1]})"); ok = False
                stack.pop()
            else:
                stack.pop()
if stack:
    print("Entornos sin cerrar:", stack); ok = False
print("Entornos: OK" if ok else "Entornos: ERRORES")

# --- 2) llaves por línea (sin contar \{ \}) ---
bal_ok = True
for i, line in enumerate(lines, 1):
    s = line.split("%", 1)[0] if not line.lstrip().startswith("%") else ""
    s = s.replace(r"\{", "").replace(r"\}", "")
    if s.count("{") != s.count("}"):
        print(f"L{i}: llaves desbalanceadas ({s.count('{')} vs {s.count('}')})"); bal_ok = False
print("Llaves: OK" if bal_ok else "Llaves: ERRORES")

# --- 3) claves ---
labels = set(re.findall(r"\\label\{([^}]*)\}", src))
bibs = set(re.findall(r"\\bibitem\{([^}]*)\}", src))
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", src))
cites = set(re.findall(r"\\cite\{([^}]*)\}", src))
missing_refs = refs - labels
missing_cites = cites - bibs
print("labels:", sorted(labels))
print("refs sin label:", sorted(missing_refs) or "ninguna")
print("cites sin bibitem:", sorted(missing_cites) or "ninguna")

# --- 4) \item fuera de listas (heurística) ---
list_envs = ("enumerate", "itemize", "description")
inlist = 0
lonely = []
for i, line in enumerate(lines, 1):
    for m in envs.finditer(line):
        typ, env = m.group(1), m.group(2)
        if env in list_envs:
            inlist += 1 if typ == "begin" else -1
    if re.search(r"^\s*\\item\b", line) and inlist == 0:
        lonely.append(i)
print("item fuera de lista:", lonely or "ninguno")
print("RESULTADO GLOBAL:", "OK" if (ok and bal_ok and not missing_refs and not missing_cites and not lonely) else "REVISAR")
