def run(n):
    total = 0
    i = 0
    while i < n:
        s = "item " + str(i) + "!"
        total = total + len(s)
        i = i + 1
    return total

print(run(5000000))
